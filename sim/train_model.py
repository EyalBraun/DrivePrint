"""
DrivePrint — Simulator Benchmark Training Pipeline (sim/train_model.py)

Trains the compact behavioral biometric classifier (16 -> 32 -> 16 -> 1 MLP)
exclusively on structured maneuver recordings from Tracks A and B ("Training Data/"),
calibrates the operating threshold directly in ESP32-WROVER Guard Mode via Purged
5-Fold Contiguous Temporal-Block Cross-Validation (+/-3-stride purge, masking the
first K-1 = 7 active windows of each CV validation block), evaluates once on unseen
free-driving Track U ("eval Data/") under the unified two-layer online protocol,
compares against Logistic Regression, Random Forest, and One-Class SVM baselines,
and saves `driveprint_live_model.pkl`.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Deterministic random seed for reproducible training and threshold calibration
np.random.seed(42)

# Sampling and sliding-window parameters (mirrored 1-to-1 in firmware/include/DrivePrintTinyML.h)
SAMPLING_RATE_HZ = 20          # 20 Hz control telemetry (50 ms interval)
WINDOW_SIZE = 40               # 2.0 s sliding window (40 samples)
STRIDE_SIZE = 10               # 0.5 s evaluation stride (10 samples)

# Exact on-device ESP32-WROVER guard state-machine parameters (DrivePrintTinyML.h & Config.h)
GUARD_SMOOTH_LEN = 4           # kSmoothLen = 4 causal active-window mean
GUARD_CONSECUTIVE_WINDOWS = 8  # GUARD_ALARM_CONSECUTIVE_WINDOWS = 8 (trigger at counter == 8)
GUARD_DECAY_STEP = 1           # Symmetric -1 decay step per active window >= activeThreshold
GUARD_HYSTERESIS = 0.10        # +0.10 unlock hysteresis margin while ALARM is active
GUARD_UNLOCK_CAP = 0.95        # Upper cap in fmaxf(tau, fminf(tau + 0.10f, 0.95f))
GUARD_UNLOCK_STREAK = 8        # Counter clears ALARM -> AUTHORIZED at 0 (8 net strides >= tau_unlock)
DEFAULT_MAX_OOF_FAR = 5.0      # Security constraint: OOF Guard-Mode Steady-State FAR <= 5.0%
DEFAULT_MAX_OOF_FRR = 12.0     # Usability constraint: OOF Guard-Mode Steady-State FRR <= 12.0%
LOGIT_CLIP_BOUND = 40.0        # Clamped logit [-40.0f, +40.0f] before sigmoid in DrivePrintTinyML.h:393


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


def _parse_finite_float(val, name):
    """Validates that `val` is a finite non-boolean numeric scalar, raising ValueError otherwise."""
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"{name} must be a finite number; got {val!r}.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number; got {val!r}.") from exc
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be a finite number; got {val!r}.")
    return fval


def fit_model_bundle(X_tr, y_tr, model_kind="mlp"):
    """
    Fits StandardScaler and the requested classifier strictly on training data:
      - 'mlp'    : DrivePrint 16 -> 32 -> 16 -> 1 MLP (alpha=0.15, balanced sample weights)
      - 'logreg' : L2-regularized Logistic Regression (balanced class weights)
      - 'rf'     : Random Forest (200 trees, balanced class weights)
      - 'ocsvm'  : RBF One-Class SVM (nu=0.05) trained strictly on Authorized (y == 1) rows
    """
    X_arr = np.asarray(X_tr)
    y_arr = np.asarray(y_tr, dtype=np.int32)
    if model_kind == "ocsvm":
        X_auth = X_arr[y_arr == 1]
        if len(X_auth) == 0:
            raise ValueError("One-Class SVM requires at least one Authorized (y == 1) training window.")
        sc = StandardScaler()
        X_auth_s = sc.fit_transform(X_auth)
        mdl = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        mdl.fit(X_auth_s)
        d_auth = mdl.decision_function(X_auth_s)
        d_scale = float(np.std(d_auth))
        if not np.isfinite(d_scale) or d_scale <= 1e-12:
            d_scale = 1.0
        return {"kind": "ocsvm", "scaler": sc, "model": mdl, "d_scale": d_scale}

    sc = StandardScaler()
    X_s = sc.fit_transform(X_arr)
    if model_kind == "mlp":
        mdl = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.15, max_iter=500, random_state=42)
        mdl.fit(X_s, y_arr, sample_weight=compute_sample_weight("balanced", y_arr))
    elif model_kind == "logreg":
        mdl = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        mdl.fit(X_s, y_arr)
    elif model_kind == "rf":
        mdl = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
        mdl.fit(X_s, y_arr)
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind!r}")
    c1 = list(mdl.classes_).index(1)
    return {"kind": model_kind, "scaler": sc, "model": mdl, "c1": c1}


def score_model_bundle(bundle, X_eval):
    """
    Produces raw per-window authorization probabilities in [0, 1] for any fitted
    model bundle produced by `fit_model_bundle()`.
    """
    X_arr = np.asarray(X_eval)
    if len(X_arr) == 0:
        return np.empty(0, dtype=np.float64)
    X_s = bundle["scaler"].transform(X_arr)
    if bundle["kind"] == "ocsvm":
        raw_d = bundle["model"].decision_function(X_s) / bundle["d_scale"]
        logits = np.clip(raw_d, -LOGIT_CLIP_BOUND, LOGIT_CLIP_BOUND)
        return 1.0 / (1.0 + np.exp(-logits))
    return bundle["model"].predict_proba(X_s)[:, bundle["c1"]].astype(np.float64)


def evaluate_guard_mode(groups, strides, raw_probs, th):
    """
    Replays the exact ESP32-WROVER on-device guard state machine over per-window
    probabilities: 4-window causal mean, symmetric decaying anomaly counter in
    [0, K=8] (+1 below active threshold, -1 at/above active threshold), clamped
    +0.10 unlock hysteresis while ALARM is active (`max(th, min(th + 0.10, 0.95))`),
    ALARM activation at counter == 8, clearance to AUTHORIZED at counter == 0, and
    full state reset across session/block boundaries and stationary idle gaps.
    """
    n = len(raw_probs)
    if len(groups) != n or len(strides) != n:
        raise ValueError(
            f"Mismatched guard-mode lengths: groups={len(groups)}, strides={len(strides)}, probs={n}."
        )
    th_val = _parse_finite_float(th, "Threshold")
    p_arr = np.asarray(raw_probs, dtype=np.float64)
    if n > 0 and not np.all(np.isfinite(p_arr)):
        raise ValueError("raw_probs passed to evaluate_guard_mode must be finite.")
    sp_arr = np.empty(n, dtype=np.float64)
    preds = np.empty(n, dtype=np.int32)
    hist, counter, in_alarm, prev_g, prev_s = [], 0, False, None, None

    for i in range(n):
        g, s = str(groups[i]), int(strides[i])
        if g != prev_g:
            hist, counter, in_alarm = [], 0, False
        elif prev_s is None or s != prev_s + 1:
            hist = []
        prev_g, prev_s = g, s

        hist.append(float(p_arr[i]))
        if len(hist) > GUARD_SMOOTH_LEN:
            hist.pop(0)
        sp = sum(hist) / len(hist)
        sp_arr[i] = sp

        act_th = max(th_val, min(th_val + GUARD_HYSTERESIS, GUARD_UNLOCK_CAP)) if in_alarm else th_val
        if sp < act_th:
            if counter < GUARD_CONSECUTIVE_WINDOWS:
                counter += 1
            if counter >= GUARD_CONSECUTIVE_WINDOWS:
                in_alarm = True
        else:
            if counter > 0:
                counter -= GUARD_DECAY_STEP
                if counter < 0:
                    counter = 0
            if in_alarm and counter == 0:
                in_alarm = False
        preds[i] = 0 if in_alarm else 1

    return sp_arr, preds


def count_alarm_episodes(groups, strides, y_true, preds, target_label=1):
    """
    Counts distinct alarm onset transitions (non-alarm -> ALARM) for windows
    matching `target_label` (default `1` = Authorized driver), resetting across
    session/block boundaries while preserving continuity across intra-session
    IDLE gaps (matching IDLE alarm freeze in `evaluate_guard_mode()`).
    """
    n = len(preds)
    if len(groups) != n or len(strides) != n or len(y_true) != n:
        raise ValueError(
            f"Mismatched episode-count lengths: groups={len(groups)}, strides={len(strides)}, "
            f"y_true={len(y_true)}, preds={n}."
        )
    episodes = 0
    in_alarm = False
    prev_g = None
    for i in range(n):
        if int(y_true[i]) != int(target_label):
            continue
        g = str(groups[i])
        if g != prev_g:
            in_alarm = False
        prev_g = g

        if int(preds[i]) == 0:
            if not in_alarm:
                episodes += 1
                in_alarm = True
        else:
            in_alarm = False
    return episodes


def calibrate_threshold(y_true, probs, max_far=5.0, warn_on_fallback=False):
    """
    Selects a frozen single-window operating threshold tau maximizing Out-of-Fold
    Balanced Accuracy subject to OOF FAR <= max_far (default 5.0%). If infeasible,
    minimizes OOF FAR tie-breaking by highest Balanced Accuracy.
    """
    max_far_val = _parse_finite_float(max_far, "max_far")
    if max_far_val < 0.0:
        raise ValueError(f"max_far must be a finite number >= 0; got {max_far!r}.")

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(y_arr) != len(p_arr):
        raise ValueError(f"Mismatched label/probability lengths: {len(y_arr)} vs {len(p_arr)}.")
    if len(p_arr) > 0 and not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities passed to calibrate_threshold must be finite.")
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.50

    best_sec_th, best_sec_bal, best_sec_far = None, -float("inf"), float("inf")
    fb_th, fb_far, fb_bal = 0.50, float("inf"), -float("inf")
    for th in np.round(np.arange(0.18, 0.855, 0.01), 2):
        th_f = float(th)
        _, bal_acc, far, _ = evaluate_metrics(y_arr, (p_arr >= th_f).astype(int))
        if far <= max_far_val and (bal_acc > best_sec_bal or (bal_acc == best_sec_bal and far < best_sec_far)):
            best_sec_bal, best_sec_far, best_sec_th = bal_acc, far, th_f
        if far < fb_far or (far == fb_far and bal_acc > fb_bal):
            fb_far, fb_bal, fb_th = far, bal_acc, th_f
    if best_sec_th is not None:
        return best_sec_th
    if warn_on_fallback:
        print(
            f"[!] WARNING: No tau in [0.18, 0.85] satisfied single-window OOF FAR <= {max_far_val:.1f}% "
            f"(min FAR = {fb_far:.2f}% at tau = {fb_th:.2f}, BalAcc = {fb_bal:.1f}%)."
        )
    return fb_th


def calibrate_guard_threshold(
    y_true,
    block_ids,
    strides,
    raw_probs,
    max_far=DEFAULT_MAX_OOF_FAR,
    max_frr=DEFAULT_MAX_OOF_FRR,
    warmup_mask_len=GUARD_CONSECUTIVE_WINDOWS - 1,
    warn_on_fallback=True,
    return_info=False,
):
    """
    Calibrates frozen Guard-Mode threshold tau* directly on Out-Of-Fold validation
    blocks by replaying the exact ESP32-WROVER decaying-counter state machine
    independently on every contiguous validation block, masking the first
    (K - 1) = 7 active windows of each block to avoid CV block-fragmentation FAR
    flooring. Uses a 3-tier rule:
      1. Dual-feasible: OOF FAR <= max_far (5.0%) AND FRR <= max_frr (12.0%) ->
         maximize Balanced Accuracy (tie-break: lower FAR, FRR).
      2. Usability-protected fallback (when max_frr is set and Tier 1 is empty):
         among OOF FRR <= max_frr, minimize FAR (tie-break: higher Balanced Accuracy).
      3. Last-resort fallback: minimize OOF FAR (tie-break: higher Balanced Accuracy).
    """
    max_far_val = _parse_finite_float(max_far, "max_far")
    if max_far_val < 0.0:
        raise ValueError(f"max_far must be a finite number >= 0; got {max_far!r}.")
    max_frr_val = None if max_frr is None else _parse_finite_float(max_frr, "max_frr")
    if max_frr_val is not None and max_frr_val < 0.0:
        raise ValueError(f"max_frr must be None or a finite number >= 0; got {max_frr!r}.")
    if (
        isinstance(warmup_mask_len, (bool, np.bool_))
        or not isinstance(warmup_mask_len, (int, np.integer))
        or int(warmup_mask_len) < 0
    ):
        raise ValueError(f"warmup_mask_len must be a non-negative integer; got {warmup_mask_len!r}.")
    mask_k = int(warmup_mask_len)

    y_arr = np.asarray(y_true)
    b_list = [str(b) for b in block_ids]
    s_raw = np.asarray(strides)
    p_arr = np.asarray(raw_probs, dtype=np.float64)
    n = len(p_arr)
    if not (len(y_arr) == len(b_list) == len(s_raw) == n):
        raise ValueError(
            f"Mismatched guard-calibration lengths: y={len(y_arr)}, blocks={len(b_list)}, "
            f"strides={len(s_raw)}, probs={n}."
        )
    if n > 0 and not np.all(np.isfinite(p_arr)):
        raise ValueError("Probabilities passed to calibrate_guard_threshold must be finite.")
    if n == 0 or len(np.unique(y_arr)) < 2:
        info = {
            "tau": 0.50,
            "oof_bal": 0.0,
            "oof_far": 0.0,
            "oof_frr": 0.0,
            "feasible": False,
            "frr_feasible": False,
            "selection_tier": "default_empty",
            "masked_windows": 0,
            "evaluated_windows": 0,
        }
        return (0.50, info) if return_info else 0.50

    s_arr = s_raw.astype(np.int64)
    df_ord = pd.DataFrame({"b": b_list, "s": s_arr, "idx": np.arange(n)})
    ord_idx_parts, steady_mask_parts = [], []
    for _, sub in df_ord.groupby("b", sort=False):
        s_sub = sub.sort_values("s", kind="mergesort")
        idxs = s_sub["idx"].to_numpy()
        ord_idx_parts.append(idxs)
        blk_mask = np.ones(len(idxs), dtype=bool)
        if mask_k > 0:
            blk_mask[: min(mask_k, len(idxs))] = False
        steady_mask_parts.append(blk_mask)

    ord_idx = np.concatenate(ord_idx_parts)
    steady_mask = np.concatenate(steady_mask_parts)
    ord_y = y_arr[ord_idx]
    ord_b = [b_list[i] for i in ord_idx]
    ord_s = s_arr[ord_idx]
    ord_p = p_arr[ord_idx]

    if not np.any(steady_mask) or len(np.unique(ord_y[steady_mask])) < 2:
        steady_mask = np.ones(n, dtype=bool)
    eval_y = ord_y[steady_mask]
    masked_count = int(np.sum(~steady_mask))
    eval_count = int(np.sum(steady_mask))

    best_dual = None
    best_frr_cap = None
    fallback = None
    for th in np.round(np.arange(0.18, 0.855, 0.01), 2):
        th_f = float(th)
        _, preds = evaluate_guard_mode(ord_b, ord_s, ord_p, th_f)
        _, bal, far, frr = evaluate_metrics(eval_y, preds[steady_mask])
        frr_ok = (max_frr_val is None) or (frr <= max_frr_val)
        if far <= max_far_val and frr_ok:
            cand = (bal, -far, -frr, th_f, far, frr)
            if best_dual is None or (cand[0], cand[1], cand[2]) > (best_dual[0], best_dual[1], best_dual[2]):
                best_dual = cand
        if max_frr_val is not None and frr <= max_frr_val:
            cap_cand = (far, -bal, frr, th_f, bal, frr)
            if best_frr_cap is None or (cap_cand[0], cap_cand[1], cap_cand[2]) < (
                best_frr_cap[0], best_frr_cap[1], best_frr_cap[2]
            ):
                best_frr_cap = cap_cand
        fb_cand = (far, -bal, frr, th_f, bal, frr)
        if fallback is None or (fb_cand[0], fb_cand[1], fb_cand[2]) < (fallback[0], fallback[1], fallback[2]):
            fallback = fb_cand

    if best_dual is not None:
        chosen_th = best_dual[3]
        info = {
            "tau": chosen_th,
            "oof_bal": best_dual[0],
            "oof_far": best_dual[4],
            "oof_frr": best_dual[5],
            "feasible": True,
            "frr_feasible": True,
            "selection_tier": "dual_feasible",
            "masked_windows": masked_count,
            "evaluated_windows": eval_count,
        }
        return (chosen_th, info) if return_info else chosen_th

    if best_frr_cap is not None:
        chosen_th = best_frr_cap[3]
        if warn_on_fallback:
            print(
                f"[!] WARNING: No tau in [0.18, 0.85] satisfied BOTH OOF Guard-Mode Steady-State "
                f"FAR <= {max_far_val:.1f}% AND FRR <= {max_frr_val:.1f}%. "
                f"Selecting FRR-capped fallback tau = {chosen_th:.2f} "
                f"(OOF FAR = {best_frr_cap[0]:.2f}%, OOF FRR = {best_frr_cap[5]:.2f}%, BalAcc = {best_frr_cap[4]:.1f}%)."
            )
        info = {
            "tau": chosen_th,
            "oof_bal": best_frr_cap[4],
            "oof_far": best_frr_cap[0],
            "oof_frr": best_frr_cap[5],
            "feasible": False,
            "frr_feasible": True,
            "selection_tier": "frr_capped_fallback",
            "masked_windows": masked_count,
            "evaluated_windows": eval_count,
        }
        return (chosen_th, info) if return_info else chosen_th

    chosen_th = fallback[3]
    if warn_on_fallback:
        frr_txt = f" and FRR <= {max_frr_val:.1f}%" if max_frr_val is not None else ""
        print(
            f"[!] WARNING: No tau in [0.18, 0.85] satisfied OOF Guard-Mode Steady-State "
            f"FAR <= {max_far_val:.1f}%{frr_txt} "
            f"(min achieved FAR = {fallback[0]:.2f}% at tau = {chosen_th:.2f}, "
            f"FRR = {fallback[5]:.2f}%, BalAcc = {fallback[4]:.1f}%). "
            f"Selecting fallback tau = {chosen_th:.2f}."
        )
    info = {
        "tau": chosen_th,
        "oof_bal": fallback[4],
        "oof_far": fallback[0],
        "oof_frr": fallback[5],
        "feasible": False,
        "frr_feasible": False,
        "selection_tier": "min_far_fallback",
        "masked_windows": masked_count,
        "evaluated_windows": eval_count,
    }
    return (chosen_th, info) if return_info else chosen_th


def compute_oof_probs(X_train, y_train, train_groups, train_strides, n_splits=5, return_blocks=False, model_kind="mlp"):
    """
    Generates leak-free Out-Of-Fold (OOF) raw window probabilities using Purged
    5-Fold Contiguous Temporal-Block Cross-Validation (+/-3-stride purge margin),
    asserting zero raw 20 Hz sample overlap in every fold and optionally returning
    unique per-(session, fold) validation block IDs for Guard-Mode OOF calibration.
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
        empty_p = np.empty(0, dtype=np.float64)
        return (empty_p, []) if return_blocks else empty_p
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
    oof_block_ids = [f"{file_ids[i]}::fold{int(fold_ids[i])}" for i in range(len(y_arr))]

    for fold_k in range(n_splits):
        val_idx = np.where(fold_ids == fold_k)[0]
        tr_idx = np.where(fold_ids != fold_k)[0]
        if len(val_idx) == 0 or len(tr_idx) == 0:
            continue

        keep = np.ones(len(tr_idx), dtype=bool)
        for vf in set(file_ids[val_idx]):
            vs = s_arr[val_idx[file_ids[val_idx] == vf]]
            keep &= ~(
                (file_ids[tr_idx] == vf)
                & (s_arr[tr_idx] >= int(vs.min()) - purge)
                & (s_arr[tr_idx] <= int(vs.max()) + purge)
            )
        clean_tr = tr_idx[keep]

        # Assertion (a): verify zero raw 20 Hz sample overlap between purged train and val
        for vf in set(file_ids[val_idx]):
            tr_vf_s = s_arr[clean_tr[file_ids[clean_tr] == vf]]
            val_vf_s = s_arr[val_idx[file_ids[val_idx] == vf]]
            if len(tr_vf_s) > 0 and len(val_vf_s) > 0:
                tr_sorted = np.sort(tr_vf_s)
                pos = np.searchsorted(tr_sorted, val_vf_s)
                min_gap = np.inf
                left = pos - 1
                ml = left >= 0
                if np.any(ml):
                    min_gap = min(min_gap, int(np.min(np.abs(val_vf_s[ml] - tr_sorted[left[ml]]))))
                mr = pos < len(tr_sorted)
                if np.any(mr):
                    min_gap = min(min_gap, int(np.min(np.abs(val_vf_s[mr] - tr_sorted[pos[mr]]))))
                assert min_gap * STRIDE_SIZE >= WINDOW_SIZE, (
                    f"Raw-sample overlap detected in fold {fold_k} session {vf}: min_stride_gap={min_gap}"
                )

        if len(clean_tr) == 0:
            p_oof[val_idx] = 0.5
            continue
        if model_kind == "ocsvm":
            if int(np.sum(y_arr[clean_tr] == 1)) == 0:
                p_oof[val_idx] = 0.5
                continue
        elif len(np.unique(y_arr[clean_tr])) < 2:
            p_oof[val_idx] = 0.5
            continue

        fold_bundle = fit_model_bundle(X_arr[clean_tr], y_arr[clean_tr], model_kind=model_kind)
        p_oof[val_idx] = score_model_bundle(fold_bundle, X_arr[val_idx])

    return (p_oof, oof_block_ids) if return_blocks else p_oof


def verify_guard_boundary_resets():
    """
    Assertion (b): verifies that `evaluate_guard_mode()` resets its 4-window
    buffer, decaying anomaly counter, and alarm state at every block/session
    boundary, clears only the 4-window smoother while FREEZING counter & alarm
    state across intra-session IDLE gaps, and enforces symmetric decaying recovery.
    """
    groups = ["sessA::fold0"] * 10 + ["sessA::fold1"] * 2 + ["sessB::fold0"] * 2
    strides = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 0, 2], dtype=np.int32)
    probs = np.array([0.05] * 9 + [0.40, 0.40, 0.40, 0.10, 0.80], dtype=np.float64)
    sp, preds = evaluate_guard_mode(groups, strides, probs, th=0.50)
    assert preds[7] == 0 and preds[8] == 0, "Expected ALARM at K=8 inside block A."
    assert np.isclose(sp[9], 0.40) and preds[9] == 0, (
        "Intra-session IDLE gap must clear 4-window smoother while freezing ALARM state."
    )
    assert np.isclose(sp[10], 0.40) and preds[10] == 1, "CV validation-block boundary failed to reset Guard Mode."
    assert np.isclose(sp[12], 0.10) and preds[12] == 1, "Session boundary failed to reset Guard Mode."
    assert np.isclose(sp[13], 0.80) and preds[13] == 1, "Intra-session IDLE gap failed to reset 4-window smoother."

    dec_g = ["dec"] * 20
    dec_s = np.arange(20, dtype=np.int32)
    dec_p = np.array([0.05] * 8 + [0.99] * 12, dtype=np.float64)
    dec_sp, dec_pr = evaluate_guard_mode(dec_g, dec_s, dec_p, th=0.50)
    assert dec_pr[7] == 0 and dec_pr[16] == 0 and dec_pr[17] == 1, (
        f"Decaying counter recovery mismatch: sp[10]={dec_sp[10]:.3f}, preds[15:19]={dec_pr[15:19].tolist()}."
    )


def verify_track_u_isolation(X_tr, g_tr, oof_block_ids, scaler, g_cl, g_op=None):
    """
    Assertion (c): verifies that Track U sessions never enter the training feature
    matrix, StandardScaler fit, or OOF threshold calibration blocks.
    """
    tr_sessions = {str(g) for g in g_tr}
    cl_sessions = {str(g) for g in g_cl}
    op_sessions = {str(g) for g in g_op} if g_op is not None else set()
    oof_sessions = {str(b).rsplit("::fold", 1)[0] for b in oof_block_ids}
    assert tr_sessions.isdisjoint(cl_sessions), "Track U Closed-Set leaked into training sessions."
    assert tr_sessions.isdisjoint(op_sessions), "Track U Open-Set leaked into training sessions."
    assert oof_sessions.issubset(tr_sessions), "OOF calibration blocks contain non-training sessions."
    assert len(oof_block_ids) == len(X_tr), "OOF block length mismatch with training matrix."
    assert int(getattr(scaler, "n_samples_seen_", -1)) == len(X_tr), (
        f"StandardScaler n_samples_seen_={getattr(scaler, 'n_samples_seen_', None)} != len(X_tr)={len(X_tr)}."
    )
    assert np.allclose(scaler.mean_, np.mean(np.asarray(X_tr, dtype=np.float64), axis=0), rtol=1e-5, atol=1e-6), (
        "StandardScaler mean_ does not match training-only X_tr mean."
    )


def evaluate_unified_two_layer(groups, strides, y_true, raw_probs, th):
    """
    Unified two-layer Track U evaluation with ZERO warm-up masking:
      - Layer 1 (Online 4-window smoothed probabilities): ROC-AUC, EER, ROC curve
      - Layer 2 (Full Guard Mode at frozen tau*): Alarm-State Balanced Accuracy,
        Alarm-State FAR, Shared Authorized FRR, and Distinct False-Alarm Episodes.
    """
    sp, preds = evaluate_guard_mode(groups, strides, raw_probs, th)
    y_arr = np.asarray(y_true)
    acc, bal, far, frr = evaluate_metrics(y_arr, preds)
    eer, eer_th = compute_eer(y_arr, sp)
    if len(y_arr) > 0 and len(np.unique(y_arr)) >= 2:
        fpr, tpr, roc_th = roc_curve(y_arr, sp)
        auc_val = float(auc(fpr, tpr))
    else:
        fpr = tpr = roc_th = np.array([], dtype=np.float64)
        auc_val = float("nan")
    episodes = count_alarm_episodes(groups, strides, y_arr, preds, target_label=1)
    return {
        "acc": acc,
        "bal": bal,
        "far": far,
        "frr": frr,
        "eer": eer,
        "eer_th": eer_th,
        "auc": auc_val,
        "fpr": fpr,
        "tpr": tpr,
        "roc_th": roc_th,
        "episodes": episodes,
        "sp": sp,
        "preds": preds,
    }


def _is_idle_win(w):
    return (
        np.max(w[:, 0]) < 0.02
        and np.max(w[:, 1]) < 0.02
        and np.max(np.abs(w[:, 2])) < 0.03
        and np.max(np.abs(w[:, 4])) < 0.05
    )


def _window_vec_16(w):
    th, br, st, d_th, d_st = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]
    return [
        np.mean(np.abs(d_st)),
        np.std(d_st),
        np.max(np.abs(d_st)),
        np.sum(((d_st[:-1] > 0) & (d_st[1:] < 0)) | ((d_st[:-1] < 0) & (d_st[1:] > 0))),
        np.mean(np.abs(st)),
        np.std(st),
        np.mean(th),
        np.std(th),
        np.mean(np.abs(d_th)),
        np.std(d_th),
        np.mean(br),
        np.std(br),
        float(np.mean(th > 0.85)),
        float(np.mean((th < 0.05) & (br < 0.05))),
        float(np.mean(br > 0.10)),
        float(np.percentile(np.abs(d_st), 90)),
    ]


def _collect_blind_active_slices(df_sub, n_samples):
    """Collects non-overlapping contiguous active segments of length `n_samples` (model-free)."""
    if n_samples < WINDOW_SIZE:
        return []
    slices = []
    if "_file_id" in df_sub.columns:
        g_cols = ["_file_id"]
    else:
        g_cols = [c for c in ("driver_name", "track", "run_number", "is_authorized") if c in df_sub.columns]
    grouped = df_sub.groupby(g_cols, sort=False, dropna=False) if g_cols else ([("default", df_sub)] if len(df_sub) > 0 else [])
    for _, grp in grouped:
        if grp.empty:
            continue
        if "timestamp_s" in grp.columns:
            grp = grp.sort_values("timestamp_s", kind="mergesort")
        vals = grp[["throttle", "brake", "steering", "d_throttle", "d_steering"]].to_numpy(dtype=np.float64)
        pos = 0
        while pos + n_samples <= len(vals):
            seg = vals[pos : pos + n_samples]
            with np.errstate(over="ignore", invalid="ignore"):
                ok = np.all(np.isfinite(seg)) and np.all(np.isfinite(seg.astype(np.float32)))
            if not ok:
                pos += STRIDE_SIZE
                continue
            has_idle = any(_is_idle_win(seg[w0 : w0 + WINDOW_SIZE]) for w0 in range(0, n_samples - WINDOW_SIZE + 1, STRIDE_SIZE))
            if not has_idle:
                slices.append(seg[:, :3].copy())
                pos += n_samples
            else:
                pos += STRIDE_SIZE
    return slices


def evaluate_handoff_latency(closed_df, open_df, score_bundle, th, auth_sec=15.0, imp_sec=20.0, return_sec=15.0):
    """
    Computes unbiased chronological Mean and Median Time-to-Alert (seconds from
    impostor onset) on Track U across Closed-Set and Open-Set cohorts without
    resetting Guard-Mode state at takeover.
    """
    dt = 1.0 / SAMPLING_RATE_HZ
    n_auth = int(round(auth_sec * SAMPLING_RATE_HZ))
    n_imp = int(round(imp_sec * SAMPLING_RATE_HZ))
    n_ret = int(round(return_sec * SAMPLING_RATE_HZ))
    t_takeover = n_auth / SAMPLING_RATE_HZ
    t_return = (n_auth + n_imp) / SAMPLING_RATE_HZ

    auth_slices = _collect_blind_active_slices(closed_df[closed_df["is_authorized"] == 1], max(n_auth, n_ret))
    cl_imp = _collect_blind_active_slices(closed_df[closed_df["is_authorized"] == 0], n_imp)
    op_imp = _collect_blind_active_slices(open_df[open_df["is_authorized"] == 0], n_imp) if open_df is not None else []
    imp_entries = [("closed", sl) for sl in cl_imp] + [("open", sl) for sl in op_imp]
    if not auth_slices or not imp_entries:
        return None

    trials = []
    for k, (cohort, imp_sl) in enumerate(imp_entries):
        a1 = auth_slices[k % len(auth_slices)][:n_auth]
        imp = imp_sl[:n_imp]
        a2 = auth_slices[(k + 1) % len(auth_slices)][:n_ret]
        stream = np.vstack([a1, imp, a2])
        n = len(stream)
        s5 = np.zeros((n, 5), dtype=np.float32)
        s5[:, :3] = stream.astype(np.float32)
        if n > 1:
            s5[1:, 3] = ((stream[1:, 0] - stream[:-1, 0]) / dt).astype(np.float32)
            s5[1:, 4] = ((stream[1:, 2] - stream[:-1, 2]) / dt).astype(np.float32)
        for seam in (len(a1), len(a1) + len(imp)):
            if 0 <= seam < n:
                s5[seam, 3] = 0.0
                s5[seam, 4] = 0.0

        events, active_fvs = [], []
        for end_i in range(WINDOW_SIZE, n + 1, STRIDE_SIZE):
            w = s5[end_i - WINDOW_SIZE : end_i]
            if _is_idle_win(w):
                events.append(("IDLE", end_i / SAMPLING_RATE_HZ, -1))
            else:
                events.append(("ACTIVE", end_i / SAMPLING_RATE_HZ, len(active_fvs)))
                active_fvs.append(np.array(_window_vec_16(w), dtype=np.float32))
        probs_act = score_model_bundle(score_bundle, np.vstack(active_fvs)) if active_fvs else np.empty(0)

        times, states = [], []
        hist, counter, in_alarm = [], 0, False
        for kind, t_val, f_idx in events:
            if kind == "IDLE":
                # Clear 4-window smoother across stops while FREEZING anomaly counter & alarm latch
                hist = []
                times.append(t_val)
                states.append("IDLE")
                continue
            times.append(t_val)
            hist.append(float(probs_act[f_idx]))
            if len(hist) > GUARD_SMOOTH_LEN:
                hist.pop(0)
            sp = sum(hist) / len(hist)
            act_th = max(th, min(th + GUARD_HYSTERESIS, GUARD_UNLOCK_CAP)) if in_alarm else th
            if sp < act_th:
                if counter < GUARD_CONSECUTIVE_WINDOWS:
                    counter += 1
                if counter >= GUARD_CONSECUTIVE_WINDOWS:
                    in_alarm = True
            else:
                if counter > 0:
                    counter -= GUARD_DECAY_STEP
                    if counter < 0:
                        counter = 0
                if in_alarm and counter == 0:
                    in_alarm = False
            states.append("ALARM" if in_alarm else "AUTHORIZED")

        pre_to = [i for i in range(len(times)) if times[i] <= t_takeover]
        al_at_takeover = bool(pre_to and states[pre_to[-1]] == "ALARM")
        al_idx = [i for i in range(len(times)) if t_takeover < times[i] <= t_return and states[i] == "ALARM"] if not al_at_takeover else []
        lat = (float(times[al_idx[0]]) - t_takeover) if al_idx else None
        trials.append((cohort, al_at_takeover, lat))

    def _summ(sub):
        elig = [t for t in sub if not t[1]]
        det = [t[2] for t in elig if t[2] is not None]
        return {
            "mean_s": float(np.mean(det)) if det else None,
            "median_s": float(np.median(det)) if det else None,
            "detected": len(det),
            "total": len(elig),
            "pre_alarmed": len(sub) - len(elig),
        }

    return {
        "overall": _summ(trials),
        "closed": _summ([t for t in trials if t[0] == "closed"]),
        "open": _summ([t for t in trials if t[0] == "open"]) if open_df is not None else None,
    }


def main(data_root=None):
    """
    Executes the end-to-end simulator training, Guard-Mode OOF calibration,
    unified two-layer Track U evaluation, 4-model baseline comparison, and
    model serialization workflow.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    if data_root is None:
        data_root = locate_data_root()
    train_df, closed_df, open_df = load_structured_datasets(data_root)

    # Print verified ESP32-WROVER firmware parity contract
    print("\nESP32-WROVER On-Device Guard Parity Contract (firmware/include/DrivePrintTinyML.h)")
    print("-" * 88)
    print(f"  Sampling / Window / Stride : {SAMPLING_RATE_HZ} Hz (50 ms) | {WINDOW_SIZE} samples (2.0 s) | {STRIDE_SIZE} samples (0.5 s)")
    print("  Idle-Window Behavior       : max(th)<0.02 & max(br)<0.02 & max(|st|)<0.03 & max(|d_st|)<0.05")
    print("                               -> CLEARS 4-win buffer, state=IDLE, FREEZES unauthStreak & inAlarm (L171-178)")
    print(f"  MLP Output Logit Clip      : [-{LOGIT_CLIP_BOUND:.1f}f, +{LOGIT_CLIP_BOUND:.1f}f] before sigmoid (L393-394)")
    print(f"  Causal Smoother & Counter  : {GUARD_SMOOTH_LEN}-window causal mean | symmetric decaying counter c in [0, {GUARD_CONSECUTIVE_WINDOWS}]")
    print(f"                               (+1 if smoothProb < actTh, -{GUARD_DECAY_STEP} if smoothProb >= actTh; ALARM at c={GUARD_CONSECUTIVE_WINDOWS})")
    print(f"  Unlock Hysteresis & Clear  : while ALARM, actTh = max(tau, min(tau + {GUARD_HYSTERESIS:.2f}, {GUARD_UNLOCK_CAP:.2f}));")
    print(f"                               ALARM clears -> AUTHORIZED when counter decays to 0 (L200-219)")
    print(f"  OOF Calibration Constraints: Steady-State FAR <= {DEFAULT_MAX_OOF_FAR:.1f}% AND FRR <= {DEFAULT_MAX_OOF_FRR:.1f}% (K-1={GUARD_CONSECUTIVE_WINDOWS - 1} CV block mask)")
    print("-" * 88)

    # Assertion (b): verify Guard-Mode resets across validation-block, session, and idle boundaries
    verify_guard_boundary_resets()

    X_train, y_train, g_train, s_train = extract_window_features(
        train_df, return_groups=True, return_strides=True
    )
    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        raise ValueError("Training Data must contain active windows from both authorized (1) and unauthorized (0) drivers.")

    X_closed, y_closed, g_closed, s_closed = extract_window_features(
        closed_df, return_groups=True, return_strides=True
    )
    if len(X_closed) == 0 or len(np.unique(y_closed)) < 2:
        raise ValueError("Closed-Set Track U evaluation requires active windows from both authorized (1) and unauthorized (0) drivers.")
    has_open = open_df is not None
    if has_open:
        X_open, y_open, g_open, s_open = extract_window_features(
            open_df, return_groups=True, return_strides=True
        )
        if len(X_open) == 0 or len(np.unique(y_open)) < 2:
            has_open = False
            open_df = None
            X_open = y_open = g_open = s_open = None
    else:
        X_open = y_open = g_open = s_open = None

    # Fit final scaler and class-balanced compact MLP strictly on Tracks A & B
    mlp_bundle = fit_model_bundle(X_train, y_train, model_kind="mlp")
    scaler = mlp_bundle["scaler"]
    nn_model = mlp_bundle["model"]

    # Calibrate and freeze tau* strictly in Guard Mode on Tracks A & B OOF blocks
    # (assertion (a) runs inside CV; assertion (c) verifies Track U isolation)
    p_oof, oof_blocks = compute_oof_probs(
        X_train, y_train, g_train, s_train, return_blocks=True, model_kind="mlp"
    )
    verify_track_u_isolation(X_train, g_train, oof_blocks, scaler, g_closed, g_open)

    single_th = calibrate_threshold(y_train, p_oof, max_far=DEFAULT_MAX_OOF_FAR, warn_on_fallback=False)
    locked_th, cal_info = calibrate_guard_threshold(
        y_train,
        oof_blocks,
        s_train,
        p_oof,
        max_far=DEFAULT_MAX_OOF_FAR,
        max_frr=DEFAULT_MAX_OOF_FRR,
        warn_on_fallback=True,
        return_info=True,
    )
    print(
        f"\nOOF Guard-Mode Calibration (Tracks A & B, Purged 5-Fold CV, K-1={GUARD_CONSECUTIVE_WINDOWS - 1} block mask, "
        f"FAR<={DEFAULT_MAX_OOF_FAR:.1f}%, FRR<={DEFAULT_MAX_OOF_FRR:.1f}%):"
        f"\n  Frozen tau* = {locked_th:.2f} [{cal_info['selection_tier']}] | OOF Steady-State BalAcc = {cal_info['oof_bal']:.1f}% | "
        f"OOF Steady-State FAR = {cal_info['oof_far']:.2f}% | OOF FRR = {cal_info['oof_frr']:.2f}% "
        f"(evaluated {cal_info['evaluated_windows']} steady windows; masked {cal_info['masked_windows']} warm-up windows)"
    )

    # Unified Two-Layer blind evaluation on Unseen Track U (NO warm-up masking!)
    p_closed = score_model_bundle(mlp_bundle, X_closed)
    cl_res = evaluate_unified_two_layer(g_closed, s_closed, y_closed, p_closed, locked_th)
    op_res = None
    if has_open:
        p_open = score_model_bundle(mlp_bundle, X_open)
        op_res = evaluate_unified_two_layer(g_open, s_open, y_open, p_open, locked_th)

    handoff = evaluate_handoff_latency(closed_df, open_df, mlp_bundle, locked_th)
    auth_u_runs = len({str(g_closed[i]) for i in range(len(y_closed)) if int(y_closed[i]) == 1})
    cl_tta_s = (
        f"{handoff['closed']['mean_s']:.2f} s"
        if (handoff and handoff.get("closed") and handoff["closed"]["mean_s"] is not None)
        else "N/A"
    )
    op_tta_s = (
        f"{handoff['open']['mean_s']:.2f} s"
        if (has_open and handoff and handoff.get("open") and handoff["open"]["mean_s"] is not None)
        else "N/A"
    )

    cl_auc_s = f"{cl_res['auc']:.3f}"
    cl_eer_s = f"{cl_res['eer']:.1f}%"
    cl_bal_s = f"{cl_res['bal']:.1f}%"
    cl_far_s = f"{cl_res['far']:.1f}%"
    cl_frr_s = f"{cl_res['frr']:.1f}%"
    cl_ep_s = f"{cl_res['episodes']} ({auth_u_runs} runs)"
    op_auc_s = f"{op_res['auc']:.3f}" if has_open else "N/A"
    op_eer_s = f"{op_res['eer']:.1f}%" if has_open else "N/A"
    op_bal_s = f"{op_res['bal']:.1f}%" if has_open else "N/A"
    op_far_s = f"{op_res['far']:.1f}%" if has_open else "N/A"
    op_frr_s = f"{op_res['frr']:.1f}%" if has_open else "N/A"
    op_ep_s = f"{op_res['episodes']} ({auth_u_runs} runs)" if has_open else "N/A"

    print(f"\nSimulator Unified Two-Layer Evaluation on Unseen Track U (Frozen Guard-Mode tau* = {locked_th:.2f})")
    print("-" * 84)
    print(f"{'Layer / Metric':<40} | {'Closed-Set (Track U)':<20} | {'Open-Set (Track U)'}")
    print("-" * 84)
    print(f"{'L1: Online 4-Win ROC-AUC':<40} | {cl_auc_s:<20} | {op_auc_s}")
    print(f"{'L1: Online 4-Win EER':<40} | {cl_eer_s:<20} | {op_eer_s}")
    print("-" * 84)
    print(f"{'L2: Guard-Mode Balanced Accuracy':<40} | {cl_bal_s:<20} | {op_bal_s}")
    print(f"{'L2: Guard-Mode Alarm-State FAR':<40} | {cl_far_s:<20} | {op_far_s}")
    print(f"{'L2: Guard-Mode Shared Authorized FRR':<40} | {cl_frr_s:<20} | {op_frr_s}")
    print(f"{'L2: Distinct False-Alarm Episodes (Auth)':<40} | {cl_ep_s:<20} | {op_ep_s}")
    print(f"{'L2: Mean Time-to-Alert (Impostor Onset)':<40} | {cl_tta_s:<20} | {op_tta_s}")
    print("-" * 84)

    # Per-Driver Breakdown on Unseen Track U
    print(f"\nPer-Driver Breakdown on Unseen Track U (Frozen Guard-Mode tau* = {locked_th:.2f})")
    print("-" * 96)
    print(f"{'Driver':<12} | {'Cohort':<20} | {'Runs':<4} | {'Act. Win':<8} | {'L2 Guard Err':<13} | {'L1 4-Win AUC':<12} | {'L1 4-Win EER'}")
    print("-" * 96)
    auth_sp = cl_res["sp"][y_closed == 1]
    seen_auth = set()
    eval_sets = [("Closed-Set", closed_df, g_closed, y_closed, cl_res["sp"], cl_res["preds"])]
    if has_open:
        eval_sets.append(("Open-Set", open_df, g_open, y_open, op_res["sp"], op_res["preds"]))
    for set_lbl, df_e, g_e, y_e, sp_e, pr_e in eval_sets:
        fmap = {fid: str(sub["driver_name"].iloc[0]) for fid, sub in df_e.groupby("_file_id", sort=False)}
        g_s = np.array([str(g) for g in g_e])
        drvs = np.array([fmap[g] for g in g_s])
        for d, auth_flag in sorted(set(zip(drvs, y_e)), key=lambda pair: (-int(pair[1]), pair[0])):
            m = (drvs == d) & (y_e == auth_flag)
            n_runs = len(set(g_s[m]))
            n_win = int(np.sum(m))
            if int(auth_flag) == 1:
                if set_lbl != "Closed-Set" or d in seen_auth:
                    continue
                seen_auth.add(d)
                ehw = np.mean(pr_e[m] == 0) * 100.0
                print(f"{d:<12} | {'Authorized':<20} | {n_runs:>4d} | {n_win:>8d} | {f'FRR {ehw:5.1f}%':<13} | {'N/A':<12} | {'N/A'}")
            else:
                ehw = np.mean(pr_e[m] == 1) * 100.0
                yp = np.concatenate([np.ones(len(auth_sp)), np.zeros(n_win)])
                sp_pair = np.concatenate([auth_sp, sp_e[m]])
                fpd, tpd, _ = roc_curve(yp, sp_pair)
                pair_auc = float(auc(fpd, tpd))
                pair_eer, _ = compute_eer(yp, sp_pair)
                print(f"{d:<12} | {f'{set_lbl} Impostor':<20} | {n_runs:>4d} | {n_win:>8d} | {f'FAR {ehw:5.1f}%':<13} | {pair_auc:>12.3f} | {pair_eer:>11.1f}%")
    print("-" * 96)

    # Baseline Model Comparison (MLP vs. Logistic Regression, Random Forest, One-Class SVM)
    comp_specs = [
        ("MLP (16-32-16-1)", "mlp"),
        ("Logistic Regression", "logreg"),
        ("Random Forest", "rf"),
        ("One-Class SVM", "ocsvm"),
    ]
    comp_rows = []
    for label, kind in comp_specs:
        if kind == "mlp":
            comp_rows.append((label, locked_th, cal_info, cl_res, op_res, handoff))
            continue
        b = fit_model_bundle(X_train, y_train, model_kind=kind)
        po, ob = compute_oof_probs(X_train, y_train, g_train, s_train, return_blocks=True, model_kind=kind)
        th_b, ci_b = calibrate_guard_threshold(
            y_train,
            ob,
            s_train,
            po,
            max_far=DEFAULT_MAX_OOF_FAR,
            max_frr=DEFAULT_MAX_OOF_FRR,
            warn_on_fallback=True,
            return_info=True,
        )
        cl_b = evaluate_unified_two_layer(g_closed, s_closed, y_closed, score_model_bundle(b, X_closed), th_b)
        op_b = evaluate_unified_two_layer(g_open, s_open, y_open, score_model_bundle(b, X_open), th_b) if has_open else None
        ho_b = evaluate_handoff_latency(closed_df, open_df if has_open else None, b, th_b)
        comp_rows.append((label, th_b, ci_b, cl_b, op_b, ho_b))

    print("\nModel Comparison on Unseen Track U (Unified Two-Layer ESP32 Guard-Mode Protocol)")
    print("  Note: One-Class SVM (RBF, nu=0.05) is fitted strictly on Authorized (y=1) training windows.")
    print("-" * 134)
    print(
        f"{'Model':<20} | {'tau*':<5} | {'OOF FAR':<7} | {'OOF FRR':<7} | "
        f"{'Cl AUC':<6} | {'Cl EER':<6} | {'Cl Bal':<6} | {'Cl FAR':<6} | {'FRR':<5} | {'Ep':<3} | {'Cl TTA':<6} | "
        f"{'Op AUC':<6} | {'Op EER':<6} | {'Op Bal':<6} | {'Op FAR':<6} | {'Op TTA'}"
    )
    print("-" * 134)
    for label, th_b, ci_b, cl_b, op_b, ho_b in comp_rows:
        cl_t = f"{ho_b['closed']['mean_s']:5.2f}s" if (ho_b and ho_b.get("closed") and ho_b["closed"]["mean_s"] is not None) else "  N/A "
        if op_b is not None:
            oa = f"{op_b['auc']:6.3f}"
            oe = f"{op_b['eer']:5.1f}%"
            ob_s = f"{op_b['bal']:5.1f}%"
            of = f"{op_b['far']:5.1f}%"
            ot = f"{ho_b['open']['mean_s']:5.2f}s" if (ho_b and ho_b.get("open") and ho_b["open"]["mean_s"] is not None) else "  N/A "
        else:
            oa = oe = ob_s = of = ot = "  N/A "
        print(
            f"{label:<20} | {th_b:<5.2f} | {ci_b['oof_far']:>6.2f}% | {ci_b['oof_frr']:>6.2f}% | "
            f"{cl_b['auc']:>6.3f} | {cl_b['eer']:>5.1f}% | {cl_b['bal']:>5.1f}% | {cl_b['far']:>5.1f}% | "
            f"{cl_b['frr']:>4.1f}% | {cl_b['episodes']:>3d} | {cl_t:<6} | "
            f"{oa} | {oe} | {ob_s} | {of} | {ot}"
        )
    print("-" * 134)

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
