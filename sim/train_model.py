"""
DrivePrint — Simulator Benchmark Training Pipeline (sim/train_model.py)

Trains the compact behavioral biometric classifier (16 -> 32 -> 16 -> 1 MLP)
exclusively on structured maneuver recordings from Tracks A and B ("Training Data/"),
calibrates the operating threshold via Purged 5-Fold Contiguous Temporal-Block
Cross-Validation (zero shared raw 20 Hz samples across folds), evaluates once on
unseen free-driving Track U ("eval Data/"), and saves `driveprint_live_model.pkl`.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Deterministic random seed for reproducible training and threshold calibration
np.random.seed(42)

# Sampling and sliding-window parameters (mirrored 1-to-1 in firmware/include/DrivePrintTinyML.h)
SAMPLING_RATE_HZ = 20   # 20 Hz control telemetry (50 ms interval)
WINDOW_SIZE = 40        # 2.0 s sliding window (40 samples)
STRIDE_SIZE = 10        # 0.5 s evaluation stride (10 samples)
ROLLING_WINDOWS = 15    # 7.5 s causal rolling consensus for offline trip evaluation


def locate_data_root(folder_path="Data"):
    """
    Resolves the simulator dataset directory across common execution working directories.
    When an explicit custom `folder_path` is provided, only that path (CWD-relative or
    script-relative) is checked so missing custom directories never silently fall back
    to the default `sim/Data` folder.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if folder_path != "Data":
        candidates = (
            folder_path,
            os.path.join(script_dir, folder_path),
        )
    else:
        candidates = (
            os.path.join(script_dir, "Data"),
            os.path.join(os.getcwd(), "sim", "Data"),
            "Data",
        )
    for cand in candidates:
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(f"Could not find Data directory for '{folder_path}'.")


def load_csv_folder(folder_path, label_tag, allow_empty=False):
    """
    Loads and sanitizes all 20 Hz telemetry CSV files in `folder_path`.
    Ensures chronological ordering, computes first-order control derivatives if absent,
    and attaches a unique `_file_id` per recording to prevent cross-session window mixing.
    """
    if not os.path.isdir(folder_path):
        if allow_empty:
            return None
        raise FileNotFoundError(f"Missing dataset directory: '{folder_path}'")

    # Case-insensitive discovery & deduplication across FAT32/Windows/POSIX filesystems
    file_map = {}
    for entry in os.listdir(folder_path):
        if not entry.lower().endswith(".csv"):
            continue
        full_path = os.path.join(folder_path, entry)
        if os.path.isfile(full_path):
            file_map[os.path.normcase(os.path.abspath(full_path))] = full_path
    csv_files = sorted(file_map.values())
    if not csv_files:
        if allow_empty:
            return None
        raise ValueError(f"No CSV files found in '{folder_path}'.")

    df_list = []
    required = ["throttle", "brake", "steering", "is_authorized"]
    for idx, file in enumerate(csv_files):
        fname = os.path.basename(file)
        try:
            df = pd.read_csv(file, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError, OSError):
            continue
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        if any(c not in df.columns for c in required):
            continue

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        if "timestamp_s" in df.columns:
            df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df = (
                df.dropna(subset=required + ["timestamp_s"])
                .sort_values("timestamp_s", kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            df = df.dropna(subset=required).reset_index(drop=True)

        # Restrict ground-truth authorization labels strictly to binary {0, 1}
        df = df[df["is_authorized"].isin([0, 1])].reset_index(drop=True)

        # Reject corrupted sessions that mix authorized (1) and unauthorized (0) labels in one file
        if df["is_authorized"].nunique() != 1:
            continue

        if len(df) < WINDOW_SIZE:
            continue

        # Preserve logged derivatives or derive backward differences at 20 Hz
        df["d_throttle"] = (
            (
                pd.to_numeric(df["d_throttle"], errors="coerce")
                if "d_throttle" in df.columns
                else (df["throttle"].diff() * SAMPLING_RATE_HZ)
            )
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        df["d_steering"] = (
            (
                pd.to_numeric(df["d_steering"], errors="coerce")
                if "d_steering" in df.columns
                else (df["steering"].diff() * SAMPLING_RATE_HZ)
            )
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        if "driver_name" not in df.columns:
            df["driver_name"] = "Unknown"
        else:
            df["driver_name"] = df["driver_name"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        if "run_number" not in df.columns:
            df["run_number"] = idx + 1
        df["_file_id"] = f"{label_tag}::{fname}"
        df_list.append(df)

    if not df_list:
        if allow_empty:
            return None
        raise ValueError(f"No valid CSV recordings parsed in '{folder_path}'.")
    return pd.concat(df_list, ignore_index=True)


def load_structured_datasets(data_root):
    """
    Loads strictly isolated dataset partitions:
      - Training Data/                -> Tracks A & B (Authorized + Closed-Set Impostors)
      - eval Data/Authorized_U_data/  -> Unseen Track U (Authorized owner)
      - eval Data/Closed Set/         -> Unseen Track U (Impostors seen on Tracks A & B)
      - eval Data/Open Set/           -> Unseen Track U (Zero-shot unseen impostors)
    """
    train_df = load_csv_folder(os.path.join(data_root, "Training Data"), "Train")
    eval_root = os.path.join(data_root, "eval Data")
    auth_df = load_csv_folder(os.path.join(eval_root, "Authorized_U_data"), "Auth_U")
    closed_unauth = load_csv_folder(os.path.join(eval_root, "Closed Set"), "Closed_U")
    open_unauth = load_csv_folder(os.path.join(eval_root, "Open Set"), "Open_U", allow_empty=True)

    closed_eval_df = pd.concat([auth_df, closed_unauth], ignore_index=True)
    open_eval_df = pd.concat([auth_df, open_unauth], ignore_index=True) if open_unauth is not None else None
    return train_df, closed_eval_df, open_eval_df


def extract_window_features(df, return_groups=False, return_strides=False):
    """
    Segments each recording into 2.0-second sliding windows (stride 0.5 s), filters
    stationary windows using four control-only thresholds, and computes the 16-D
    track-invariant behavioral control feature vector matching DrivePrintTinyML.h.
    """
    features, labels, groups, strides = [], [], [], []
    if "_file_id" in df.columns:
        group_cols = ["_file_id"]
    else:
        group_cols = [c for c in ("driver_name", "track", "run_number", "is_authorized") if c in df.columns]

    grouped = df.groupby(group_cols, sort=False, dropna=False) if group_cols else ([("default", df)] if len(df) > 0 else [])

    with np.errstate(over="ignore", invalid="ignore"):
        for keys, group in grouped:
            if group.empty:
                continue
            if group["is_authorized"].isna().any() or group["is_authorized"].nunique() != 1:
                continue
            label_raw = group["is_authorized"].iloc[0]
            if isinstance(label_raw, (bool, np.bool_)) or label_raw not in (0, 1):
                continue
            if "timestamp_s" in group.columns:
                group = group.sort_values("timestamp_s", kind="mergesort")
            vals = group[["throttle", "brake", "steering", "d_throttle", "d_steering"]].to_numpy(dtype=np.float64)
            label = int(label_raw)
            if isinstance(keys, tuple):
                group_id = str(keys[0]) if len(keys) == 1 else "::".join(map(str, keys))
            else:
                group_id = str(keys)

            for s in range(0, len(vals) - WINDOW_SIZE + 1, STRIDE_SIZE):
                w = vals[s : s + WINDOW_SIZE]
                th, br, st, d_th, d_st = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]

                # Control-only idle filter (zero speed or GPS sensors required)
                if (
                    np.max(th) < 0.02
                    and np.max(br) < 0.02
                    and np.max(np.abs(st)) < 0.03
                    and np.max(np.abs(d_st)) < 0.05
                ):
                    continue

                # Exact 16-D feature vector matching firmware/include/DrivePrintTinyML.h
                features.append([
                    np.mean(np.abs(d_st)),                                                      # 0:  Mean |dSteering/dt|
                    np.std(d_st),                                                               # 1:  Signed std(dSteering/dt)
                    np.max(np.abs(d_st)),                                                       # 2:  Max |dSteering/dt|
                    np.sum(((d_st[:-1] > 0) & (d_st[1:] < 0)) | ((d_st[:-1] < 0) & (d_st[1:] > 0))),  # 3:  Steering derivative sign reversals
                    np.mean(np.abs(st)),                        # 4:  Mean |Steering|
                    np.std(st),                                 # 5:  Signed std(Steering)
                    np.mean(th),                                # 6:  Mean Throttle
                    np.std(th),                                 # 7:  Std(Throttle)
                    np.mean(np.abs(d_th)),                      # 8:  Mean |dThrottle/dt|
                    np.std(d_th),                               # 9:  Signed std(dThrottle/dt)
                    np.mean(br),                                # 10: Mean Brake
                    np.std(br),                                 # 11: Std(Brake)
                    float(np.mean(th > 0.85)),                  # 12: Sustained full-throttle ratio
                    float(np.mean((th < 0.05) & (br < 0.05))),  # 13: Coasting ratio
                    float(np.mean(br > 0.10)),                  # 14: Active braking ratio
                    float(np.percentile(np.abs(d_st), 90)),     # 15: 90th percentile of |dSteering/dt|
                ])
                labels.append(label)
                groups.append(group_id)
                strides.append(s // STRIDE_SIZE)

        X_arr = np.array(features, dtype=np.float32) if features else np.empty((0, 16), dtype=np.float32)
    y_arr = np.array(labels, dtype=np.int32)
    s_arr = np.array(strides, dtype=np.int32)
    if len(X_arr) > 0:
        finite_mask = np.all(np.isfinite(X_arr), axis=1)
        if not np.all(finite_mask):
            X_arr = X_arr[finite_mask]
            y_arr = y_arr[finite_mask]
            groups = [g for g, keep in zip(groups, finite_mask) if keep]
            s_arr = s_arr[finite_mask]
    if return_groups and return_strides:
        return X_arr, y_arr, groups, s_arr
    if return_groups:
        return X_arr, y_arr, groups
    if return_strides:
        return X_arr, y_arr, s_arr
    return X_arr, y_arr


def evaluate_metrics(y_true, y_pred):
    """
    Computes Accuracy, Balanced Accuracy, False Acceptance Rate (FAR), and
    False Rejection Rate (FRR) as percentages.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError(f"Mismatched label lengths: {len(y_t)} vs {len(y_p)}.")
    if len(y_t) == 0:
        return 0.0, 0.0, 0.0, 0.0
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    total = tn + fp + fn + tp
    acc = ((tp + tn) / total) * 100.0 if total > 0 else 0.0
    far = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    frr = (fn / (fn + tp)) * 100.0 if (fn + tp) > 0 else 0.0
    bal_acc = 100.0 - 0.5 * (far + frr)
    return acc, bal_acc, far, frr


def compute_eer(y_true, probs):
    """
    Computes the Equal Error Rate (EER, where FAR == FRR) directly from the exact
    ROC curve by linearly interpolating the `FPR - FNR == 0` crossing.
    """
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(y_arr) != len(p_arr):
        raise ValueError(f"Mismatched label/probability lengths: {len(y_arr)} vs {len(p_arr)}.")
    if len(p_arr) > 0 and not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities passed to compute_eer must be finite.")
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_arr, p_arr)
    fnr = 1.0 - tpr
    diff = fpr - fnr

    zero_idx = np.where(diff == 0.0)[0]
    if len(zero_idx) > 0:
        i = int(zero_idx[0])
        th = float(thresholds[i]) if np.isfinite(thresholds[i]) else float(np.max(p_arr))
        return float(fpr[i] * 100.0), th

    cross = np.where((diff[:-1] < 0.0) & (diff[1:] > 0.0))[0]
    if len(cross) > 0:
        i = int(cross[0])
        d0, d1 = float(diff[i]), float(diff[i + 1])
        w = abs(d0) / (abs(d0) + abs(d1)) if (abs(d0) + abs(d1)) > 0.0 else 0.5
        eer = float(fpr[i] + w * (fpr[i + 1] - fpr[i]))
        t0, t1 = float(thresholds[i]), float(thresholds[i + 1])
        if np.isfinite(t0) and np.isfinite(t1):
            th = t0 + w * (t1 - t0)
        elif np.isfinite(t1):
            th = t1
        elif np.isfinite(t0):
            th = t0
        else:
            th = float(np.max(p_arr))
        return eer * 100.0, float(th)

    i = int(np.argmin(np.abs(diff)))
    th = float(thresholds[i]) if np.isfinite(thresholds[i]) else float(np.max(p_arr))
    return float(0.5 * (fpr[i] + fnr[i]) * 100.0), th


def calibrate_threshold(y_true, probs, max_far=5.0):
    """
    Selects a frozen operating threshold tau maximizing Out-of-Fold Balanced Accuracy
    subject to the security constraint OOF FAR <= max_far (default 5.0%).
    """
    if isinstance(max_far, (bool, np.bool_)) or max_far is None:
        raise ValueError(f"max_far must be a finite number >= 0; got {max_far!r}.")
    try:
        max_far_val = float(max_far)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_far must be a finite number >= 0; got {max_far!r}.") from exc
    if not np.isfinite(max_far_val) or max_far_val < 0.0:
        raise ValueError(f"max_far must be a finite number >= 0; got {max_far!r}.")

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(y_arr) != len(p_arr):
        raise ValueError(f"Mismatched label/probability lengths: {len(y_arr)} vs {len(p_arr)}.")
    if len(p_arr) > 0 and not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities passed to calibrate_threshold must be finite.")
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.50
    best_sec_th, best_sec_bal = None, -float("inf")
    fallback_th, fallback_score = 0.50, -float("inf")
    for th in np.arange(0.18, 0.86, 0.01):
        _, bal_acc, far, frr = evaluate_metrics(y_arr, (p_arr >= th).astype(int))
        if far <= max_far_val and bal_acc > best_sec_bal:
            best_sec_bal, best_sec_th = bal_acc, float(th)
        score = bal_acc - 1.4 * far - 1.2 * frr
        if score > fallback_score:
            fallback_score, fallback_th = score, float(th)
    return best_sec_th if best_sec_th is not None else fallback_th


def rolling_probs(groups, probs, window=ROLLING_WINDOWS):
    """
    Computes a strictly causal per-session rolling average of posterior probabilities
    (no backward-fill look-ahead), matching real-time warm-up accumulation.
    """
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)) or int(window) < 1:
        raise ValueError(f"window must be a positive integer; got {window!r}.")
    g_list = [str(g) for g in groups]
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(g_list) != len(p_arr):
        raise ValueError(f"Mismatched rolling_probs lengths: groups={len(g_list)} vs probs={len(p_arr)}.")
    if len(p_arr) == 0:
        return np.empty(0, dtype=np.float64)
    df_r = pd.DataFrame({"g": g_list, "p": p_arr})
    return (
        df_r.groupby("g", sort=False)["p"]
        .transform(lambda s: s.rolling(window=int(window), min_periods=1).mean())
        .values
    )


def compute_oof_probs(X_train, y_train, train_groups, train_strides, n_splits=5):
    """
    Generates leak-free Out-Of-Fold (OOF) probabilities using Purged 5-Fold Contiguous
    Temporal-Block Cross-Validation:
      1. Partitions every training session chronologically into 5 contiguous blocks (k = 0..4).
      2. In fold k, holds out block k of every session for validation and trains on all other blocks.
      3. Purges any training window within +/- 3 stride steps (WINDOW_SIZE/STRIDE_SIZE - 1)
         of a held-out validation block in the same session, guaranteeing zero shared raw
         20 Hz samples between training and validation folds.
    """
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, (int, np.integer)) or int(n_splits) < 2:
        raise ValueError(f"n_splits must be an integer >= 2; got {n_splits!r}.")
    n_splits = int(n_splits)
    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train)
    s_raw = np.asarray(train_strides)
    if s_raw.ndim != 1 or y_arr.ndim != 1:
        raise ValueError(f"y_train and train_strides must be 1D; got shapes y={y_arr.shape}, strides={s_raw.shape}.")
    if len(s_raw) > 0:
        if s_raw.dtype == np.bool_:
            raise ValueError("train_strides must contain finite numeric indices, not booleans.")
        try:
            s_float = s_raw.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"train_strides must contain finite numeric indices: {exc}") from exc
        if not np.all(np.isfinite(s_float)):
            raise ValueError("train_strides passed to compute_oof_probs must be finite.")
        s_arr = s_float.astype(np.int64)
    else:
        s_arr = np.empty(0, dtype=np.int64)
    if not (len(X_arr) == len(y_arr) == len(train_groups) == len(s_arr)):
        raise ValueError(
            f"Mismatched OOF input lengths: X={len(X_arr)}, y={len(y_arr)}, "
            f"groups={len(train_groups)}, strides={len(s_arr)}."
        )
    if len(y_arr) == 0:
        return np.empty(0, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X_train must be a 2D array; got shape {X_arr.shape}.")
    file_ids = np.array([str(g) for g in train_groups])
    df_m = pd.DataFrame({"f": file_ids, "s": s_arr, "idx": np.arange(len(y_arr))})
    fold_ids = np.zeros(len(y_arr), dtype=np.int32)

    for _, sub in df_m.groupby("f", sort=False):
        idxs = sub.sort_values("s", kind="mergesort")["idx"].values
        n = len(idxs)
        fold_ids[idxs] = (np.arange(n) * n_splits) // max(n, 1)

    purge = (WINDOW_SIZE // STRIDE_SIZE) - 1  # 3 overlapping stride steps (1.5 s)
    p_oof = np.full(len(y_arr), 0.5, dtype=np.float64)

    for fold_k in range(n_splits):
        val_idx = np.where(fold_ids == fold_k)[0]
        tr_idx = np.where(fold_ids != fold_k)[0]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue

        # Purge training windows whose 2.0 s span overlaps the held-out block in the same session
        keep = np.ones(len(tr_idx), dtype=bool)
        for vf in set(file_ids[val_idx]):
            vs = s_arr[val_idx[file_ids[val_idx] == vf]]
            keep &= ~(
                (file_ids[tr_idx] == vf)
                & (s_arr[tr_idx] >= int(vs.min()) - purge)
                & (s_arr[tr_idx] <= int(vs.max()) + purge)
            )
        clean_tr = tr_idx[keep]
        if len(clean_tr) == 0 or len(np.unique(y_arr[clean_tr])) < 2:
            p_oof[val_idx] = 0.5
            continue

        # Fit StandardScaler and MLP strictly inside the purged training fold
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_arr[clean_tr])
        mdl = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.15, max_iter=500, random_state=42)
        mdl.fit(X_tr_s, y_arr[clean_tr], sample_weight=compute_sample_weight("balanced", y_arr[clean_tr]))
        c1 = list(mdl.classes_).index(1)
        p_oof[val_idx] = mdl.predict_proba(sc.transform(X_arr[val_idx]))[:, c1]

    return p_oof


def main(data_root=None):
    """
    Executes the end-to-end simulator training, OOF calibration, blind Track U evaluation,
    and model serialization workflow.
    """
    if data_root is None:
        data_root = locate_data_root()
    train_df, closed_df, open_df = load_structured_datasets(data_root)

    X_train, y_train, g_train, s_train = extract_window_features(
        train_df, return_groups=True, return_strides=True
    )
    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        raise ValueError("Training Data must contain active windows from both authorized (1) and unauthorized (0) drivers.")

    X_closed, y_closed, g_closed = extract_window_features(closed_df, return_groups=True)
    if len(X_closed) == 0 or len(np.unique(y_closed)) < 2:
        raise ValueError("Closed-Set Track U evaluation requires active windows from both authorized (1) and unauthorized (0) drivers.")
    has_open = open_df is not None
    if has_open:
        X_open, y_open, g_open = extract_window_features(open_df, return_groups=True)
        if len(X_open) == 0 or len(np.unique(y_open)) < 2:
            has_open = False

    # Fit final scaler and class-balanced compact MLP on Tracks A & B
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    nn_model = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.15, max_iter=500, random_state=42)
    nn_model.fit(X_train_s, y_train, sample_weight=compute_sample_weight("balanced", y_train))

    # Calibrate and freeze operating thresholds strictly on Tracks A & B OOF scores
    c1 = list(nn_model.classes_).index(1)
    p_oof = compute_oof_probs(X_train, y_train, g_train, s_train)
    single_th = calibrate_threshold(y_train, p_oof)
    locked_th = calibrate_threshold(y_train, rolling_probs(g_train, p_oof))

    # Blind one-shot evaluation on Unseen Track U (Closed-Set)
    r_closed = rolling_probs(g_closed, nn_model.predict_proba(scaler.transform(X_closed))[:, c1])
    _, bal_c, far_c, frr_c = evaluate_metrics(y_closed, (r_closed >= locked_th).astype(int))
    eer_c, _ = compute_eer(y_closed, r_closed)
    fpr_c, tpr_c, _ = roc_curve(y_closed, r_closed)
    auc_c = auc(fpr_c, tpr_c)

    # Blind one-shot evaluation on Unseen Track U (Open-Set)
    if has_open:
        r_open = rolling_probs(g_open, nn_model.predict_proba(scaler.transform(X_open))[:, c1])
        _, bal_o, far_o, frr_o = evaluate_metrics(y_open, (r_open >= locked_th).astype(int))
        eer_o, _ = compute_eer(y_open, r_open)
        fpr_o, tpr_o, _ = roc_curve(y_open, r_open)
        auc_o = auc(fpr_o, tpr_o)

    print(f"\nSimulator Evaluation on Unseen Track U (Frozen tau = {locked_th:.2f})")
    print("-" * 74)
    print(f"{'Metric':<30} | {'Closed-Set (Track U)':<20} | {'Open-Set (Track U)'}")
    print("-" * 74)
    print(f"{'Balanced Accuracy':<30} | {f'{bal_c:.1f}%':<20} | {f'{bal_o:.1f}%' if has_open else 'N/A'}")
    print(f"{'False Acceptance Rate (FAR)':<30} | {f'{far_c:.1f}%':<20} | {f'{far_o:.1f}%' if has_open else 'N/A'}")
    print(f"{'False Rejection Rate (FRR)':<30} | {f'{frr_c:.1f}%':<20} | {f'{frr_o:.1f}%' if has_open else 'N/A'}")
    print(f"{'ROC-AUC':<30} | {f'{auc_c:.3f}':<20} | {f'{auc_o:.3f}' if has_open else 'N/A'}")
    print(f"{'Equal Error Rate (EER)':<30} | {f'{eer_c:.1f}%':<20} | {f'{eer_o:.1f}%' if has_open else 'N/A'}")
    print("-" * 74)

    # Serialize model bundle for sim/live_guard.py
    out_dir = os.path.dirname(os.path.abspath(__file__))
    auth_drivers = train_df[train_df["is_authorized"] == 1]["driver_name"].unique()
    joblib.dump(
        {
            "nn_model": nn_model,
            "scaler": scaler,
            "threshold_nn": float(locked_th),
            "single_th_nn": float(single_th),
            "window_size": WINDOW_SIZE,
            "stride_size": STRIDE_SIZE,
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "authorized_driver": str(auth_drivers[0]) if len(auth_drivers) > 0 else "Owner",
        },
        os.path.join(out_dir, "driveprint_live_model.pkl"),
    )


if __name__ == "__main__":
    main()
