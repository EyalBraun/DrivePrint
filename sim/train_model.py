"""
DrivePrint — Biometric Training & Blind Track-Invariant Evaluation Pipeline (sim/train_model.py)

Trains a class-balanced Compact Neural Network (MLP: 16 -> 32 -> 16 -> 1) exclusively on
Tracks A & B ("Training Data/") and evaluates driver authentication on completely unseen
Track D ("eval Data/") under two distinct threat regimes:
  1. Closed Set + Authorized : Impostors whose driving styles on Tracks A/B were seen in training,
                               tested on unseen Track D geometry.
  2. Open Set + Authorized   : Completely unseen zero-shot impostors never encountered in training,
                               tested on unseen Track D geometry.

Key methodological safeguards:
  - Strict recording-level window isolation (zero cross-file boundary windows).
  - Purged 5-Fold Contiguous Temporal-Block Cross-Validation (1.5s boundary purge) on Training Data
    to calibrate decision thresholds without any leakage from evaluation splits.
  - Class-balanced Accuracy, FAR, FRR, interpolated Equal Error Rate (EER), and ROC-AUC reporting.
"""

import os
import glob
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Fixed seed for deterministic training and threshold calibration
np.random.seed(42)

# Sliding-window configuration (2.0s window, 0.5s stride @ 20 Hz)
SAMPLING_RATE_HZ = 20
WINDOW_SECONDS = 2.0
STRIDE_SECONDS = 0.5
WINDOW_SIZE = int(WINDOW_SECONDS * SAMPLING_RATE_HZ)   # 40 samples
STRIDE_SIZE = int(STRIDE_SECONDS * SAMPLING_RATE_HZ)   # 10 samples

# Continuous vehicle-level rolling consensus window (15 strides = 7.5s)
ROLLING_WINDOWS = 15


def locate_data_root(folder_path="Data"):
    """
    Resolves the dataset root directory ('sim/Data') regardless of whether the script
    is invoked from the repository root or from inside 'sim/'.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, folder_path),
        os.path.join(script_dir, "Data"),
        os.path.join(os.getcwd(), "sim", "Data"),
        folder_path,
        os.path.join(os.getcwd(), "Data"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(f"Could not find Data directory in '{os.path.join(script_dir, 'Data')}'.")


def load_csv_folder(folder_path, label_tag, allow_empty=False):
    """
    Loads and validates all CSV telemetry recordings from a split directory.
    Drops incomplete/corrupted trailing rows (e.g., from abrupt SD power-off) and tags
    each recording with a unique `_file_id` so windows never span across separate runs.
    """
    if not os.path.isdir(folder_path):
        if allow_empty:
            return None
        raise FileNotFoundError(f"Missing expected dataset directory: '{folder_path}'")

    file_map = {
        os.path.normcase(os.path.abspath(f)): f
        for f in glob.glob(os.path.join(folder_path, "*.csv"))
    }
    csv_files = sorted(file_map.values())

    if not csv_files:
        if allow_empty:
            print(f"[*] {label_tag} (0 files — skipped)")
            return None
        raise ValueError(f"No CSV files found inside '{folder_path}' ({label_tag}).")

    print(f"[*] {label_tag} ({len(csv_files)} files):")
    df_list = []
    required_cols = ["throttle", "brake", "steering", "is_authorized"]

    for idx, file in enumerate(csv_files):
        fname = os.path.basename(file)
        print(f"    - {fname}")
        try:
            df = pd.read_csv(file)
            df.columns = [col.strip() for col in df.columns]

            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                print(f"[!] Warning: Skipping '{fname}' (missing required columns: {missing})")
                continue

            # Coerce numeric telemetry columns and drop any truncated/NaN rows
            for col in required_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if "timestamp_s" in df.columns:
                df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce")
                df = df.dropna(subset=required_cols + ["timestamp_s"])
                df = df.sort_values("timestamp_s", kind="mergesort").reset_index(drop=True)
            else:
                df = df.dropna(subset=required_cols).reset_index(drop=True)

            if len(df) < WINDOW_SIZE:
                print(f"[!] Warning: Skipping '{fname}' (fewer than {WINDOW_SIZE} valid samples)")
                continue

            if "d_throttle" not in df.columns:
                df["d_throttle"] = (df["throttle"].diff() * SAMPLING_RATE_HZ).fillna(0.0)
            else:
                df["d_throttle"] = pd.to_numeric(df["d_throttle"], errors="coerce").fillna(0.0)

            if "d_steering" not in df.columns:
                df["d_steering"] = (df["steering"].diff() * SAMPLING_RATE_HZ).fillna(0.0)
            else:
                df["d_steering"] = pd.to_numeric(df["d_steering"], errors="coerce").fillna(0.0)

            if "driver_name" not in df.columns:
                df["driver_name"] = "Unknown"
            if "run_number" not in df.columns:
                df["run_number"] = idx + 1

            df["_file_id"] = f"{label_tag}::{fname}"
            df_list.append(df)
        except Exception as exc:
            print(f"[!] Warning: Could not parse {file}: {exc}")

    if not df_list:
        if allow_empty:
            return None
        raise ValueError(f"No valid CSV files could be parsed in '{folder_path}'.")

    return pd.concat(df_list, ignore_index=True)


def load_structured_datasets(data_root):
    """
    Loads the structured dataset hierarchy:
      - Training Data/                : Tracks A & B (Authorized + Seen Unauthorized)
      - eval Data/Authorized_D_data/  : Unseen Track D (Authorized Owner)
      - eval Data/Closed Set/         : Unseen Track D (Seen Unauthorized Impostors)
      - eval Data/Open Set/           : Unseen Track D (Unseen Zero-Shot Impostors, optional)
    """
    train_dir = os.path.join(data_root, "Training Data")
    eval_root = os.path.join(data_root, "eval Data")
    auth_eval_dir = os.path.join(eval_root, "Authorized_D_data")
    closed_eval_dir = os.path.join(eval_root, "Closed Set")
    open_eval_dir = os.path.join(eval_root, "Open Set")

    train_df = load_csv_folder(train_dir, "Training Data")
    auth_eval_df = load_csv_folder(auth_eval_dir, "Eval — Authorized (Track D)")
    closed_unauth_df = load_csv_folder(closed_eval_dir, "Eval — Closed Set (Seen Impostors, Track D)")
    open_unauth_df = load_csv_folder(open_eval_dir, "Eval — Open Set (Unseen Impostors, Track D)", allow_empty=True)

    closed_eval_df = pd.concat([auth_eval_df, closed_unauth_df], ignore_index=True)
    open_eval_df = (
        pd.concat([auth_eval_df, open_unauth_df], ignore_index=True)
        if open_unauth_df is not None
        else None
    )

    return train_df, closed_eval_df, open_eval_df


def extract_window_features(df, return_groups=False):
    """
    Slices each recording independently into 2.0-second windows (0.5s stride) and computes
    16 track-invariant neuromotor behavioral features while discarding stationary IDLE segments.
    """
    features_list = []
    labels_list = []
    groups_list = []

    if "_file_id" in df.columns:
        group_cols = ["_file_id"]
    else:
        group_cols = ["driver_name", "track"]
        if "run_number" in df.columns:
            group_cols.append("run_number")

    for keys, group in df.groupby(group_cols, sort=False):
        if "timestamp_s" in group.columns:
            group = group.sort_values("timestamp_s", kind="mergesort")
        vals = group[["throttle", "brake", "steering", "d_throttle", "d_steering"]].values
        label = int(group["is_authorized"].iloc[0])

        for start_idx in range(0, len(vals) - WINDOW_SIZE + 1, STRIDE_SIZE):
            win = vals[start_idx : start_idx + WINDOW_SIZE]
            th = win[:, 0]
            br = win[:, 1]
            st = win[:, 2]
            d_th = win[:, 3]
            d_st = win[:, 4]

            # Discard pure stationary IDLE windows where all driving inputs are inactive
            if (
                np.max(th) < 0.02
                and np.max(br) < 0.02
                and np.max(np.abs(st)) < 0.03
                and np.max(np.abs(d_st)) < 0.05
            ):
                continue

            feat_vec = [
                np.mean(np.abs(d_st)),                              # 1. Mean abs steering rate
                np.std(d_st),                                       # 2. Steering rate std
                np.max(np.abs(d_st)),                               # 3. Peak steering rate
                np.sum((d_st[:-1] * d_st[1:]) < 0),                 # 4. Steering direction reversals
                np.mean(np.abs(st)),                                # 5. Mean abs steering angle
                np.std(st),                                         # 6. Steering angle std
                np.mean(th),                                        # 7. Mean throttle
                np.std(th),                                         # 8. Throttle std
                np.mean(np.abs(d_th)),                              # 9. Mean abs throttle rate
                np.std(d_th),                                       # 10. Throttle rate std
                np.mean(br),                                        # 11. Mean brake
                np.std(br),                                         # 12. Brake std
                float(np.mean(th > 0.85)),                          # 13. Full-throttle engagement ratio
                float(np.mean((th < 0.05) & (br < 0.05))),          # 14. Zero-pedal coasting ratio
                float(np.mean(br > 0.10)),                          # 15. Active braking engagement ratio
                float(np.percentile(np.abs(d_st), 90)),             # 16. 90th-percentile steering rate
            ]
            features_list.append(feat_vec)
            labels_list.append(label)
            groups_list.append(keys)

    X_arr = np.array(features_list, dtype=np.float32)
    y_arr = np.array(labels_list, dtype=np.int32)
    if return_groups:
        return X_arr, y_arr, groups_list
    return X_arr, y_arr


def evaluate_security_metrics(y_true, y_pred):
    """
    Computes class-balanced Accuracy (%), False Acceptance Rate - FAR (%),
    and False Rejection Rate - FRR (%) so unequal driver counts never skew Accuracy.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    frr = (fn / (fn + tp)) * 100.0 if (fn + tp) > 0 else 0.0
    bal_acc = 100.0 - 0.5 * (far + frr)
    return bal_acc, far, frr


def evaluate_full_metrics(y_true, y_pred):
    """
    Computes Overall Accuracy (%), Balanced Accuracy (%), FAR (%), FRR (%),
    and exact confusion matrix counts (TN, FP, FN, TP).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = tn + fp + fn + tp
    overall_acc = ((tp + tn) / total) * 100.0 if total > 0 else 0.0
    far = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    frr = (fn / (fn + tp)) * 100.0 if (fn + tp) > 0 else 0.0
    bal_acc = 100.0 - 0.5 * (far + frr)
    return overall_acc, bal_acc, far, frr, int(tn), int(fp), int(fn), int(tp)


def compute_eer_and_threshold(y_true, probs):
    """
    Finds the Equal Error Rate (EER, where FAR == FRR) and its corresponding decision
    threshold via a 1,001-point sweep with linear zero-crossing interpolation.
    """
    ths = np.linspace(0.0, 1.0, 1001)
    fars = np.empty_like(ths)
    frrs = np.empty_like(ths)

    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)
    n_pos = np.sum(pos_mask)
    n_neg = np.sum(neg_mask)

    for i, th in enumerate(ths):
        preds = (probs >= th)
        fars[i] = (np.sum(preds & neg_mask) / n_neg) * 100.0 if n_neg > 0 else 0.0
        frrs[i] = (np.sum((~preds) & pos_mask) / n_pos) * 100.0 if n_pos > 0 else 0.0

    diff = fars - frrs
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) > 0:
        idx = int(sign_changes[0])
        d0, d1 = diff[idx], diff[idx + 1]
        weight = abs(d0) / (abs(d0) + abs(d1)) if (abs(d0) + abs(d1)) > 0 else 0.5
        eer_th = float(ths[idx] + weight * (ths[idx + 1] - ths[idx]))
        eer_val = float(fars[idx] + weight * (fars[idx + 1] - fars[idx]))
    else:
        idx = int(np.argmin(np.abs(diff)))
        eer_th = float(ths[idx])
        eer_val = float(0.5 * (fars[idx] + frrs[idx]))

    return eer_val, eer_th


def calibrate_optimal_threshold(y_true, probs):
    """
    Calibrates the operating security threshold strictly on Training Data out-of-fold
    probabilities, prioritizing FAR <= 5% and FRR <= 10%.
    """
    best_th = 0.50
    best_score = -float("inf")

    for th in np.arange(0.18, 0.82, 0.01):
        preds = (probs >= th).astype(int)
        acc, far, frr = evaluate_security_metrics(y_true, preds)

        bonus = 0.0
        if far <= 5.0:
            bonus += 15.0
        if frr <= 10.0:
            bonus += 15.0
        if far <= 4.5 and frr <= 9.5:
            bonus += 20.0

        score = acc - (1.4 * far) - (1.2 * frr) + bonus
        if score > best_score:
            best_score = score
            best_th = float(th)

    return best_th


def compute_rolling_probabilities(groups, probs, window=ROLLING_WINDOWS):
    """
    Computes continuous rolling mean probability per recording file independently
    so probabilities never bleed across separate sessions.
    """
    df_roll = pd.DataFrame({
        "group": [str(g) for g in groups],
        "prob": probs,
    })

    def smooth_series(s):
        rolled = s.rolling(window=window, min_periods=3).mean()
        return rolled.bfill().fillna(s.expanding().mean())

    return df_roll.groupby("group", sort=False)["prob"].transform(smooth_series).values


def save_closed_vs_open_comparison_graph(closed_res, open_res, locked_th, script_dir, prefix="forza"):
    """
    Renders and saves a high-resolution grouped bar chart comparing Accuracy, FAR, and FRR on:
      1. Closed Set + Authorized (Seen impostors on unseen Track D)
      2. Open Set + Authorized   (Unseen impostors on unseen Track D, when available)
    """
    fig, ax = plt.subplots(figsize=(9.2, 5.6))

    metrics_names = [
        "Accuracy (%)\n[Target > 90%]",
        "FAR (%)\n[Target < 5%]",
        "FRR (%)\n[Target < 10%]",
    ]
    closed_vals = [closed_res["acc"], closed_res["far"], closed_res["frr"]]
    x = np.arange(len(metrics_names))

    if open_res is not None:
        open_vals = [open_res["acc"], open_res["far"], open_res["frr"]]
        width = 0.34
        rects_closed = ax.bar(
            x - width / 2, closed_vals, width, color="#1d4ed8", alpha=0.92,
            label=f"Closed Set + Authorized (AUC = {closed_res['auc']:.3f})",
        )
        rects_open = ax.bar(
            x + width / 2, open_vals, width, color="#ea580c", alpha=0.90,
            label=f"Open Set + Authorized (AUC = {open_res['auc']:.3f})",
        )
    else:
        rects_closed = ax.bar(
            x, closed_vals, 0.42, color="#1d4ed8", alpha=0.92,
            label=f"Closed Set + Authorized (AUC = {closed_res['auc']:.3f})",
        )
        rects_open = []

    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Closed Set vs. Open Set Evaluation on Unseen Track D (Locked Th = {locked_th:.2f})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # Plot target benchmark dashed reference lines across each metric group
    ax.axhline(y=90, xmin=0.03, xmax=0.31, color="#111827", linestyle="--", linewidth=1.8,
               label="Target Benchmarks (>90% Acc, <5% FAR, <10% FRR)")
    ax.axhline(y=5, xmin=0.36, xmax=0.64, color="#111827", linestyle="--", linewidth=1.8)
    ax.axhline(y=10, xmin=0.69, xmax=0.97, color="#111827", linestyle="--", linewidth=1.8)
    ax.legend(fontsize=9.3, loc="upper right", framealpha=0.95)

    target_vals = [90.0, 5.0, 10.0]
    for idx, rect in enumerate(rects_closed):
        h = rect.get_height()
        label_y = max(h, target_vals[idx]) if abs(h - target_vals[idx]) < 4.0 else h
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, label_y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )

    for idx, rect in enumerate(rects_open):
        h = rect.get_height()
        label_y = max(h, target_vals[idx]) if abs(h - target_vals[idx]) < 4.0 else h
        ax.annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, label_y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#9a3412",
        )

    plt.tight_layout()

    graph_path = os.path.join(script_dir, f"{prefix}_real_results_graph.png")
    try:
        plt.savefig(graph_path, dpi=300)
        print(f"[v] Closed vs. Open Set comparison graph saved as '{graph_path}'")
    except Exception as exc:
        print(f"[!] Could not save comparison graph to '{graph_path}': {exc}")
    finally:
        plt.close(fig)


def save_roc_curve_comparison(y_closed, p_closed, closed_res, y_open, p_open, open_res, script_dir, prefix="forza"):
    """
    Renders and saves a ROC curve comparing Closed Set + Authorized vs. Open Set + Authorized,
    highlighting both the Locked Security Threshold and Equal Error Rate (EER) operating points.
    """
    fpr_cl, tpr_cl, _ = roc_curve(y_closed, p_closed)
    locked_th = closed_res["th"]

    fig, ax = plt.subplots(figsize=(7.2, 5.8))

    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.2)
    ax.plot([0, 1], [1, 0], color="#cbd5e1", linestyle=":", linewidth=1.2, label="EER Line (FAR = FRR)")

    ax.plot(fpr_cl, tpr_cl, color="#1d4ed8", linewidth=2.5,
            label=f"Closed Set + Auth (AUC = {closed_res['auc']:.3f})")
    ax.scatter(
        [closed_res["far"] / 100.0],
        [1.0 - closed_res["frr"] / 100.0],
        color="#1d4ed8", edgecolors="black", s=70, zorder=6,
    )

    if open_res is not None and y_open is not None and p_open is not None:
        fpr_op, tpr_op, _ = roc_curve(y_open, p_open)
        ax.plot(fpr_op, tpr_op, color="#ea580c", linewidth=2.5,
                label=f"Open Set + Auth (AUC = {open_res['auc']:.3f})")
        ax.scatter(
            [open_res["far"] / 100.0],
            [1.0 - open_res["frr"] / 100.0],
            color="#ea580c", edgecolors="black", s=70, zorder=6,
        )

    ax.scatter([], [], color="#111827", edgecolors="black", s=60,
               label=f"Locked Security Th = {locked_th:.2f}")

    ax.scatter(
        [closed_res["eer"] / 100.0],
        [1.0 - closed_res["eer"] / 100.0],
        color="#1d4ed8", edgecolors="black", marker="D", s=65, zorder=7,
        label=f"Closed EER = {closed_res['eer']:.1f}% (EER Th = {closed_res['eer_th']:.2f})",
    )
    if open_res is not None:
        ax.scatter(
            [open_res["eer"] / 100.0],
            [1.0 - open_res["eer"] / 100.0],
            color="#ea580c", edgecolors="black", marker="D", s=65, zorder=7,
            label=f"Open EER = {open_res['eer']:.1f}% (EER Th = {open_res['eer_th']:.2f})",
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False Positive Rate (FAR)", fontsize=11)
    ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    plt.tight_layout()

    roc_path = os.path.join(script_dir, f"{prefix}_roc_curve.png")
    try:
        plt.savefig(roc_path, dpi=300)
        print(f"[v] ROC comparison curve saved as '{roc_path}'")
    except Exception as exc:
        print(f"[!] Could not save ROC graph to '{roc_path}': {exc}")
    finally:
        plt.close(fig)


def save_confusion_matrices_figure(closed_res, open_res, locked_th, script_dir, prefix="forza"):
    """
    Renders and saves publication-ready side-by-side Confusion Matrices (Fig. 3)
    for Closed-Set and Open-Set evaluation on unseen Track D, displaying both exact
    window counts and row-normalized classification rates (1-FAR, FAR, FRR, 1-FRR).
    """
    domain_label = "Forza Simulation" if prefix == "forza" else "Physical ESP32 Prototype"
    panels = [
        ("(a) Closed-Set Evaluation (Unseen Track D)", closed_res, "Blues"),
    ]
    if open_res is not None:
        panels.append(("(b) Open-Set Evaluation (Unseen Track D)", open_res, "Oranges"))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.7 * n_panels, 5.1))
    if n_panels == 1:
        axes = [axes]

    for ax, (panel_title, res, cmap_name) in zip(axes, panels):
        tn, fp, fn, tp = res["tn"], res["fp"], res["fn"], res["tp"]
        counts = np.array([[tn, fp], [fn, tp]], dtype=np.int32)
        row_sums = counts.sum(axis=1, keepdims=True)
        row_pcts = np.divide(
            counts * 100.0,
            row_sums,
            out=np.zeros_like(counts, dtype=np.float64),
            where=(row_sums > 0),
        )

        im = ax.imshow(row_pcts, interpolation="nearest", cmap=cmap_name, vmin=0.0, vmax=100.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Row Rate (%)", fontsize=9.5)

        cell_tags = [
            [f"TN = {tn:,}\n({row_pcts[0, 0]:.1f}%)", f"FP = {fp:,}\n(FAR: {row_pcts[0, 1]:.1f}%)"],
            [f"FN = {fn:,}\n(FRR: {row_pcts[1, 0]:.1f}%)", f"TP = {tp:,}\n({row_pcts[1, 1]:.1f}%)"],
        ]
        for r in range(2):
            for c in range(2):
                text_color = "white" if row_pcts[r, c] > 52.0 else "#111827"
                ax.text(
                    c,
                    r,
                    cell_tags[r][c],
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10.5,
                    fontweight="bold",
                )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Rejected\n(Pred: Unauth)", "Accepted\n(Pred: Auth)"], fontsize=9.8, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Unauthorized\n(True: 0)", "Authorized\n(True: 1)"], fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Model Decision", fontsize=10.5, fontweight="bold", labelpad=6)
        ax.set_ylabel("Ground-Truth Driver", fontsize=10.5, fontweight="bold", labelpad=6)
        ax.set_title(
            f"{panel_title}\nAcc = {res['overall_acc']:.1f}% | Bal. Acc = {res['acc']:.1f}%",
            fontsize=11.0,
            fontweight="bold",
            pad=10,
        )

    fig.suptitle(
        f"Confusion Matrices on Unseen Track D ({domain_label}, Locked Th = {locked_th:.2f})",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    cm_path = os.path.join(script_dir, f"{prefix}_confusion_matrices.png")
    try:
        plt.savefig(cm_path, dpi=300)
        print(f"[v] Fig. 3 Confusion matrices saved as '{cm_path}'")
    except Exception as exc:
        print(f"[!] Could not save confusion matrices to '{cm_path}': {exc}")
    finally:
        plt.close(fig)


def compute_leak_free_oof_probabilities(X_train, y_train, train_groups, n_splits=5):
    """
    Computes strictly leak-free Out-of-Fold (OOF) posterior probabilities on Training Data:
      1. Partitions each recording into contiguous temporal blocks for StratifiedGroupKFold.
      2. Purges the 3 overlapping boundary windows (1.5s) between adjacent train/validation blocks
         so zero raw 20 Hz samples are shared across fold boundaries.
      3. Fits StandardScaler and balanced sample weights strictly inside each training fold.
    """
    file_ids = np.array([str(g) for g in train_groups])
    df_meta = pd.DataFrame({"file": file_ids, "idx": np.arange(len(y_train)), "y": y_train})

    block_groups = np.empty(len(y_train), dtype=object)
    pos_in_file = np.zeros(len(y_train), dtype=np.int32)
    for fname, sub in df_meta.groupby("file", sort=False):
        idxs = sub["idx"].values
        n = len(idxs)
        b_ids = (np.arange(n) * n_splits) // max(n, 1)
        pos_in_file[idxs] = np.arange(n)
        for local_i, global_i in enumerate(idxs):
            block_groups[global_i] = f"{fname}::block{b_ids[local_i]}"

    # Ensure each class has enough distinct temporal blocks for StratifiedGroupKFold
    auth_blocks = len(set(block_groups[y_train == 1]))
    unauth_blocks = len(set(block_groups[y_train == 0]))
    effective_splits = min(n_splits, auth_blocks, unauth_blocks)
    if effective_splits < 2:
        raise ValueError(
            "Training Data is too short for temporal cross-validation (need at least 2 temporal blocks per class)."
        )

    overlap_purge = (WINDOW_SIZE // STRIDE_SIZE) - 1  # 3 windows = 1.5s overlap buffer
    sgkf = StratifiedGroupKFold(n_splits=effective_splits)
    p_oof = np.zeros(len(y_train), dtype=np.float64)

    for tr_idx, val_idx in sgkf.split(X_train, y_train, block_groups):
        # Purge training windows within 3 strides of any validation window from the same file
        val_files = set(file_ids[val_idx])
        keep_mask = np.ones(len(tr_idx), dtype=bool)
        for vf in val_files:
            vf_val_pos = pos_in_file[val_idx[file_ids[val_idx] == vf]]
            min_p, max_p = int(vf_val_pos.min()), int(vf_val_pos.max())
            same_file = (file_ids[tr_idx] == vf)
            tr_pos = pos_in_file[tr_idx]
            near_boundary = same_file & (tr_pos >= (min_p - overlap_purge)) & (tr_pos <= (max_p + overlap_purge))
            keep_mask &= ~near_boundary

        clean_tr_idx = tr_idx[keep_mask]
        if len(clean_tr_idx) == 0 or len(np.unique(y_train[clean_tr_idx])) < 2:
            clean_tr_idx = tr_idx

        fold_scaler = StandardScaler()
        X_f_tr = fold_scaler.fit_transform(X_train[clean_tr_idx])
        X_f_val = fold_scaler.transform(X_train[val_idx])
        sw_fold = compute_sample_weight("balanced", y_train[clean_tr_idx])

        fold_nn = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.15,
            max_iter=500,
            random_state=42,
        )
        fold_nn.fit(X_f_tr, y_train[clean_tr_idx], sample_weight=sw_fold)
        c1 = list(fold_nn.classes_).index(1)
        p_oof[val_idx] = fold_nn.predict_proba(X_f_val)[:, c1]

    return p_oof


def main(data_root=None, output_dir=None, prefix="forza", model_filename="driveprint_live_model.pkl", export_to_esp32=False):
    print("=" * 88)
    print("=== DrivePrint Project: Biometric Training & Closed vs. Open Set Evaluation ===")
    print("=" * 88)

    # 1. Load structured Training & Dual Evaluation datasets
    if data_root is None:
        data_root = locate_data_root()
    train_df, closed_eval_df, open_eval_df = load_structured_datasets(data_root)

    # 2. Extract 2.0-second neuromotor behavioral windows
    X_train, y_train, train_groups = extract_window_features(train_df, return_groups=True)
    X_closed, y_closed, closed_groups = extract_window_features(closed_eval_df, return_groups=True)
    has_open = open_eval_df is not None
    if has_open:
        X_open, y_open, open_groups = extract_window_features(open_eval_df, return_groups=True)
        if len(X_open) == 0 or len(np.unique(y_open)) < 2:
            print("[!] Warning: Open Set lacks active windows from both classes — skipping Open Set evaluation.")
            has_open = False
            X_open = y_open = open_groups = None
    else:
        X_open = y_open = open_groups = None

    print(
        f"\n[*] Training Windows           : {len(X_train):5d} "
        f"(Authorized: {np.sum(y_train == 1)}, Unauthorized: {np.sum(y_train == 0)})"
    )
    print(
        f"[*] Eval 1 (Closed + Auth)     : {len(X_closed):5d} "
        f"(Authorized: {np.sum(y_closed == 1)}, Closed Unauth: {np.sum(y_closed == 0)})"
    )
    if has_open:
        print(
            f"[*] Eval 2 (Open + Auth)       : {len(X_open):5d} "
            f"(Authorized: {np.sum(y_open == 1)}, Open Unauth:   {np.sum(y_open == 0)})"
        )

    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        print("\n[!] ERROR: Training Data must contain active driving runs for both Authorized and Unauthorized drivers.")
        return
    if len(X_closed) == 0 or len(np.unique(y_closed)) < 2:
        print("\n[!] ERROR: Closed Set evaluation requires active Track D runs in both Authorized_D_data/ and Closed Set/.")
        return

    # 3. Fit StandardScaler strictly on Training Data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_closed_scaled = scaler.transform(X_closed)
    X_open_scaled = scaler.transform(X_open) if has_open else None

    # 4. Train class-balanced Compact Neural Network strictly on Training Data
    sample_weights_train = compute_sample_weight("balanced", y_train)
    nn_model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        alpha=0.15,
        max_iter=500,
        random_state=42,
    )
    nn_model.fit(X_train_scaled, y_train, sample_weight=sample_weights_train)

    # 5. Leak-Free Purged Temporal-Block Cross-Validation on Training Data to lock thresholds
    class_1_nn = list(nn_model.classes_).index(1)
    p_tr_nn = compute_leak_free_oof_probabilities(X_train, y_train, train_groups, n_splits=5)
    p_closed_nn = nn_model.predict_proba(X_closed_scaled)[:, class_1_nn]
    p_open_nn = nn_model.predict_proba(X_open_scaled)[:, class_1_nn] if has_open else None

    single_th_nn = calibrate_optimal_threshold(y_train, p_tr_nn)

    print("\n" + "=" * 98)
    print(f"=== Single-Window (2.0s) Blind Evaluation (Locked Th = {single_th_nn:.2f}) ===")
    print("=" * 98)
    print(
        f"{'Evaluation Set':<28} | {'Locked Th':<9} | {'Accuracy':<9} | "
        f"{'Bal. Acc':<9} | {'FAR (<5%)':<9} | {'FRR (<10%)'}"
    )
    print("-" * 98)

    eval_pairs = [("Closed Set + Authorized", y_closed, p_closed_nn)]
    if has_open:
        eval_pairs.append(("Open Set + Authorized", y_open, p_open_nn))

    for eval_name, y_ev, p_ev in eval_pairs:
        ov_s, bal_s, far_s, frr_s, _, _, _, _ = evaluate_full_metrics(y_ev, (p_ev >= single_th_nn).astype(int))
        print(
            f"{eval_name:<28} | {single_th_nn:>9.2f} | {ov_s:>7.1f}%  | "
            f"{bal_s:>7.1f}%  | {far_s:>7.1f}%  | {frr_s:>8.1f}%"
        )
    print("-" * 98)

    # 6. Continuous Vehicle-Level Evaluation (Rolling Consensus Buffer)
    y_roll_tr = compute_rolling_probabilities(train_groups, p_tr_nn, window=ROLLING_WINDOWS)
    best_roll_th = calibrate_optimal_threshold(y_train, y_roll_tr)
    train_eer, train_eer_th = compute_eer_and_threshold(y_train, y_roll_tr)

    y_roll_closed = compute_rolling_probabilities(closed_groups, p_closed_nn, window=ROLLING_WINDOWS)
    pred_closed = (y_roll_closed >= best_roll_th).astype(int)
    ov_cl, acc_cl, far_cl, frr_cl, tn_cl, fp_cl, fn_cl, tp_cl = evaluate_full_metrics(y_closed, pred_closed)
    eer_cl, eer_th_cl = compute_eer_and_threshold(y_closed, y_roll_closed)
    fpr_cl, tpr_cl, _ = roc_curve(y_closed, y_roll_closed)
    auth_pct_cl = round(100.0 * float(np.sum(y_closed == 1)) / len(y_closed))
    closed_res = {
        "overall_acc": ov_cl, "acc": acc_cl, "far": far_cl, "frr": frr_cl, "th": best_roll_th,
        "auc": auc(fpr_cl, tpr_cl), "eer": eer_cl, "eer_th": eer_th_cl,
        "tn": tn_cl, "fp": fp_cl, "fn": fn_cl, "tp": tp_cl,
        "split_str": f"{auth_pct_cl}/{100 - auth_pct_cl}",
    }

    if has_open:
        y_roll_open = compute_rolling_probabilities(open_groups, p_open_nn, window=ROLLING_WINDOWS)
        pred_open = (y_roll_open >= best_roll_th).astype(int)
        ov_op, acc_op, far_op, frr_op, tn_op, fp_op, fn_op, tp_op = evaluate_full_metrics(y_open, pred_open)
        eer_op, eer_th_op = compute_eer_and_threshold(y_open, y_roll_open)
        fpr_op, tpr_op, _ = roc_curve(y_open, y_roll_open)
        auth_pct_op = round(100.0 * float(np.sum(y_open == 1)) / len(y_open))
        open_res = {
            "overall_acc": ov_op, "acc": acc_op, "far": far_op, "frr": frr_op, "th": best_roll_th,
            "auc": auc(fpr_op, tpr_op), "eer": eer_op, "eer_th": eer_th_op,
            "tn": tn_op, "fp": fp_op, "fn": fn_op, "tp": tp_op,
            "split_str": f"{auth_pct_op}/{100 - auth_pct_op}",
        }
    else:
        y_roll_open = None
        open_res = None

    print("\n" + "=" * 118)
    print(
        f"=== Continuous Rolling Evaluation on Unseen Track D "
        f"(Locked Security Th = {best_roll_th:.2f} | Train OOF EER = {train_eer:.1f}% @ Th = {train_eer_th:.2f}) ==="
    )
    print("=" * 118)
    print(
        f"{'Evaluation Set':<24} | {'Th':<5} | {'Accuracy':<9} | {'Bal. Acc':<9} | "
        f"{'FAR (<5%)':<9} | {'FRR (<10%)':<10} | {'EER (%)':<8} | {'EER Th':<6} | {'ROC-AUC'}"
    )
    print("-" * 118)
    print(
        f"{'Closed Set + Authorized':<24} | {best_roll_th:>5.2f} | {ov_cl:>7.1f}%  | "
        f"{acc_cl:>7.1f}%  | {far_cl:>7.1f}%  | {frr_cl:>8.1f}%  | "
        f"{eer_cl:>6.1f}%  | {eer_th_cl:>6.2f} | {closed_res['auc']:>7.3f}"
    )
    if open_res is not None:
        print(
            f"{'Open Set + Authorized':<24} | {best_roll_th:>5.2f} | {open_res['overall_acc']:>7.1f}%  | "
            f"{open_res['acc']:>7.1f}%  | {open_res['far']:>7.1f}%  | {open_res['frr']:>8.1f}%  | "
            f"{open_res['eer']:>6.1f}%  | {open_res['eer_th']:>6.2f} | {open_res['auc']:>7.3f}"
        )
    print("-" * 118)

    # Print formatted paper summary table + confusion matrix breakdown
    op_acc_s = f"{open_res['overall_acc']:.1f}%" if open_res else "N/A"
    op_bal_s = f"{open_res['acc']:.1f}%" if open_res else "N/A"
    op_far_s = f"{open_res['far']:.1f}%" if open_res else "N/A"
    op_frr_s = f"{open_res['frr']:.1f}%" if open_res else "N/A"
    op_auc_s = f"{open_res['auc']:.3f}" if open_res else "N/A"
    op_eer_s = f"{open_res['eer']:.1f}% (Th={open_res['eer_th']:.2f})" if open_res else "N/A"
    split_note = (
        f"Closed {closed_res['split_str']}, Open {open_res['split_str']} (Auth/Unauth)"
        if open_res
        else f"Closed {closed_res['split_str']} (Auth/Unauth)"
    )

    print("\n" + "=" * 108)
    print("=== Paper Summary Table (Unseen Track D — Continuous Rolling Evaluation) ===")
    print("=" * 108)
    print(f"{'Metric':<30} | {'Closed-Set (Track D)':<22} | {'Open-Set (Track D)':<22} | {'Notes / Split'}")
    print("-" * 108)
    print(f"{'Accuracy':<30} | {f'{ov_cl:.1f}%':<22} | {op_acc_s:<22} | Overall classification rate")
    print(f"{'Balanced Accuracy':<30} | {f'{acc_cl:.1f}%':<22} | {op_bal_s:<22} | {split_note}")
    print(f"{'False Acceptance Rate (FAR)':<30} | {f'{far_cl:.1f}%':<22} | {op_far_s:<22} | Impostor accepted ({fp_cl}/{fp_cl + tn_cl} Closed)")
    print(f"{'False Rejection Rate (FRR)':<30} | {f'{frr_cl:.1f}%':<22} | {op_frr_s:<22} | Owner rejected ({fn_cl}/{fn_cl + tp_cl} Auth)")
    print(f"{'ROC-AUC':<30} | {f'{closed_res['auc']:.3f}':<22} | {op_auc_s:<22} | Threshold-independent separability")
    print(f"{'Equal Error Rate (EER)':<30} | {f'{eer_cl:.1f}% (Th={eer_th_cl:.2f})':<22} | {op_eer_s:<22} | Operating point where FAR = FRR")
    print("-" * 108)
    print(
        f"[*] Closed-Set Confusion Matrix : TN={tn_cl}, FP={fp_cl}, FN={fn_cl}, TP={tp_cl} "
        f"(Total={tn_cl + fp_cl + fn_cl + tp_cl})"
    )
    if open_res is not None:
        print(
            f"[*] Open-Set Confusion Matrix   : TN={open_res['tn']}, FP={open_res['fp']}, "
            f"FN={open_res['fn']}, TP={open_res['tp']} "
            f"(Total={open_res['tn'] + open_res['fp'] + open_res['fn'] + open_res['tp']})"
        )

    # 7. Save Closed vs. Open Set Comparison Figures (Bar Chart, ROC Curve, Fig. 3 Confusion Matrices)
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    save_closed_vs_open_comparison_graph(closed_res, open_res, best_roll_th, output_dir, prefix=prefix)
    save_roc_curve_comparison(y_closed, y_roll_closed, closed_res, y_open, y_roll_open, open_res, output_dir, prefix=prefix)
    save_confusion_matrices_figure(closed_res, open_res, best_roll_th, output_dir, prefix=prefix)

    # 8. Serialize trained live model bundle (and optionally export ESP32 C++ header)
    auth_drivers = train_df[train_df["is_authorized"] == 1]["driver_name"].unique()
    model_bundle = {
        "nn_model": nn_model,
        "scaler": scaler,
        "threshold_nn": float(best_roll_th),
        "single_th_nn": float(single_th_nn),
        "window_size": WINDOW_SIZE,
        "stride_size": STRIDE_SIZE,
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "authorized_driver": str(auth_drivers[0]) if len(auth_drivers) > 0 else "Eyal",
    }
    model_path = os.path.join(output_dir, model_filename)
    try:
        joblib.dump(model_bundle, model_path)
        print(f"[v] Live model bundle exported to '{model_path}'")
        if export_to_esp32:
            from export_esp32_model import export_model_to_esp32_header
            export_model_to_esp32_header(pkl_path=model_path)
    except Exception as exc:
        print(f"[!] Could not save/export model: {exc}")


if __name__ == "__main__":
    main()
