"""
DrivePrint — Physical ESP32-WROVER Training, Evaluation & Export Pipeline
(firmware/train_esp32_model.py)

Self-contained training and evaluation workflow for 20 Hz MicroSD telemetry stored
in `firmware/Data/` (or any DrivePrint dataset via `--data-dir`):
  1. Trains a class-balanced compact MLP (16 -> 32 -> 16 -> 1) exclusively on
     Tracks A and B with Purged 5-Fold Contiguous Temporal-Block CV (+/-3-stride
     purge margin) and dual-constrained Guard-Mode OOF threshold calibration
     (FAR <= 5.0% and FRR <= 12.0%, masking the first K-1 = 7 active windows of
     each CV validation block to prevent block-fragmentation FAR flooring).
  2. Performs unified two-layer one-shot blind evaluation on unseen Track U
     matching the exact ESP32-WROVER online logic (4-window causal mean,
     symmetric decaying anomaly counter in [0, K=8], +0.10 clamped unlock
     hysteresis, IDLE counter/alarm freeze with 4-window smoother clear, and
     full reset on session/block boundaries):
       - Layer 1 (Online 4-window probabilities, threshold-independent): ROC-AUC,
         EER, and ROC curve data.
       - Layer 2 (Full Guard Mode at frozen tau*, NO warm-up masking): Alarm-State
         Balanced Accuracy, Alarm-State FAR, Shared Authorized FRR, Distinct
         False-Alarm Episodes, and Mean Time-to-Alert (Closed-Set & Open-Set).
       - Per-driver Track U breakdown and 4-model baseline comparison (MLP vs.
         Logistic Regression, Random Forest, and One-Class SVM).
       - Quantitative ablation study (A1-A4) and 16-D permutation feature importance.
  3. Saves four minimalist 300-DPI publication figures (`esp32_roc_curve.png`,
     `esp32_live_handoff_pt.png`, `esp32_ablation_study.png`,
     `esp32_feature_importance.png`).
  4. Exports frozen StandardScaler and MLP parameters (1,121 float32 values = 4.38 KiB)
     to `firmware/include/DrivePrintModelWeights.h`.
"""

import os
import re
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance

# Deterministic seed for reproducible training, ablation, and permutation importance
np.random.seed(42)

# Clean academic typography for generated figures
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

# Telemetry and sliding-window constants (mirrored 1-to-1 in DrivePrintTinyML.h)
SAMPLING_RATE_HZ = 20          # 20 Hz control sampling rate (dt = 0.05 s)
WINDOW_SIZE = 40               # 2.0 s sliding window (40 samples)
STRIDE_SIZE = 10               # 0.5 s step stride (10 samples)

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

# Ordered 16-D behavioral control feature definitions (indices 0..15)
FEATURE_SPECS = [
    ("Mean |ΔSteering/Δt|", "Control-Transition Sharpness"),     # 0
    ("ΔSteering/Δt Std", "Control-Transition Sharpness"),        # 1
    ("Max |ΔSteering/Δt|", "Control-Transition Sharpness"),      # 2
    ("Steering Reversals", "Control Rhythm & Occupancy"),        # 3
    ("Mean |Steering|", "Control Actuation Intensity"),          # 4
    ("Steering Std", "Control Actuation Intensity"),             # 5
    ("Mean Throttle", "Control Actuation Intensity"),            # 6
    ("Throttle Std", "Control Actuation Intensity"),             # 7
    ("Mean |ΔThrottle/Δt|", "Control-Transition Sharpness"),     # 8
    ("ΔThrottle/Δt Std", "Control-Transition Sharpness"),        # 9
    ("Mean Brake", "Control Actuation Intensity"),               # 10
    ("Brake Std", "Control Actuation Intensity"),                # 11
    ("Full-Throttle Ratio", "Control Rhythm & Occupancy"),       # 12
    ("Coast Ratio", "Control Rhythm & Occupancy"),               # 13
    ("Active Braking Ratio", "Control Rhythm & Occupancy"),      # 14
    ("90th-Pct |ΔSteering/Δt|", "Control-Transition Sharpness"), # 15
]

# Non-derivative raw-control feature subset used for Ablation A1 (omits d_steering/d_throttle)
RAW_ONLY_INDICES = [4, 5, 6, 7, 10, 11, 12, 13, 14]


# ============================================================================
# DATA LOADING & 16-D FEATURE EXTRACTION
# ============================================================================

def load_csv_folder(folder_path, tag, allow_empty=False):
    """
    Loads all valid 20 Hz telemetry CSV recordings from `folder_path`, enforces
    chronological timestamp ordering, computes first-order derivatives when absent,
    and assigns a unique `_file_id` to keep sliding windows isolated per session.
    """
    if not os.path.isdir(folder_path):
        if allow_empty:
            return None
        raise FileNotFoundError(f"Missing directory: '{folder_path}'")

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

    frames = []
    req = ["throttle", "brake", "steering", "is_authorized"]
    for idx, fpath in enumerate(csv_files):
        fname = os.path.basename(fpath)
        try:
            df = pd.read_csv(fpath, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError, OSError):
            continue
        df.columns = [str(c).strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        if any(c not in df.columns for c in req):
            continue

        for c in req:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

        if "timestamp_s" in df.columns:
            df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df = (
                df.dropna(subset=req + ["timestamp_s"])
                .sort_values("timestamp_s", kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            df = df.dropna(subset=req).reset_index(drop=True)

        # Restrict ground-truth authorization labels strictly to binary {0, 1}
        df = df[df["is_authorized"].isin([0, 1])].reset_index(drop=True)

        # Reject corrupted sessions that mix authorized (1) and unauthorized (0) labels in one file
        if df["is_authorized"].nunique() != 1:
            continue

        if len(df) < WINDOW_SIZE:
            continue

        # Preserve logged first-order derivatives or derive 20 Hz backward differences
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
        df["_file_id"] = f"{tag}::{fname}"
        frames.append(df)

    if not frames:
        if allow_empty:
            return None
        raise ValueError(f"No valid CSV files parsed in '{folder_path}'.")
    return pd.concat(frames, ignore_index=True)


def load_datasets(data_root):
    """
    Loads the strictly isolated DrivePrint split hierarchy:
      - Training Data/                -> Tracks A & B (Authorized + Closed-Set Impostors)
      - eval Data/Authorized_U_data/  -> Unseen Track U (Authorized owner)
      - eval Data/Closed Set/         -> Unseen Track U (Impostors seen in training)
      - eval Data/Open Set/           -> Unseen Track U (Zero-shot unseen impostors)
    """
    train_df = load_csv_folder(os.path.join(data_root, "Training Data"), "Train")
    eval_root = os.path.join(data_root, "eval Data")
    auth_df = load_csv_folder(os.path.join(eval_root, "Authorized_U_data"), "Auth_U")
    closed_unauth = load_csv_folder(os.path.join(eval_root, "Closed Set"), "Closed_U")
    open_unauth = load_csv_folder(os.path.join(eval_root, "Open Set"), "Open_U", allow_empty=True)

    closed_df = pd.concat([auth_df, closed_unauth], ignore_index=True)
    open_df = pd.concat([auth_df, open_unauth], ignore_index=True) if open_unauth is not None else None
    return train_df, closed_df, open_df


def _window_vec_16(w):
    """
    Computes the exact 16-D track-invariant behavioral control feature vector
    from a (40, 5) window [throttle, brake, steering, d_throttle, d_steering].
    Matches `DrivePrintBiometricGuard::extractFeatures16()` in DrivePrintTinyML.h 1-to-1.
    """
    th, br, st, d_th, d_st = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]
    return [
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
    ]


def _is_idle(w):
    """
    Four-channel control-only idle detector (zero speed or GPS sensors):
    returns True when all driver inputs remain negligible across the full 2.0 s window.
    """
    return (
        np.max(w[:, 0]) < 0.02
        and np.max(w[:, 1]) < 0.02
        and np.max(np.abs(w[:, 2])) < 0.03
        and np.max(np.abs(w[:, 4])) < 0.05
    )


def extract_windows(df, return_strides=False, filter_idle=True):
    """
    Extracts sliding 2.0 s (stride 0.5 s) 16-D feature matrices per recording session,
    optionally removing stationary idle windows and returning exact chronological stride indices.
    """
    feats, labels, groups, strides = [], [], [], []
    if "_file_id" in df.columns:
        g_cols = ["_file_id"]
    else:
        g_cols = [c for c in ("driver_name", "track", "run_number", "is_authorized") if c in df.columns]

    grouped = df.groupby(g_cols, sort=False, dropna=False) if g_cols else ([("default", df)] if len(df) > 0 else [])

    with np.errstate(over="ignore", invalid="ignore"):
        for keys, grp in grouped:
            if grp.empty:
                continue
            if grp["is_authorized"].isna().any() or grp["is_authorized"].nunique() != 1:
                continue
            lbl_raw = grp["is_authorized"].iloc[0]
            if isinstance(lbl_raw, (bool, np.bool_)) or lbl_raw not in (0, 1):
                continue
            if "timestamp_s" in grp.columns:
                grp = grp.sort_values("timestamp_s", kind="mergesort")
            vals = grp[["throttle", "brake", "steering", "d_throttle", "d_steering"]].to_numpy(dtype=np.float64)
            lbl = int(lbl_raw)
            if isinstance(keys, tuple):
                gid = str(keys[0]) if len(keys) == 1 else "::".join(map(str, keys))
            else:
                gid = str(keys)

            for s in range(0, len(vals) - WINDOW_SIZE + 1, STRIDE_SIZE):
                w = vals[s : s + WINDOW_SIZE]
                if filter_idle and _is_idle(w):
                    continue
                feats.append(_window_vec_16(w))
                labels.append(lbl)
                groups.append(gid)
                strides.append(s // STRIDE_SIZE)

        X = np.array(feats, dtype=np.float32) if feats else np.empty((0, 16), dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    s_arr = np.array(strides, dtype=np.int32)
    if len(X) > 0:
        finite_mask = np.all(np.isfinite(X), axis=1)
        if not np.all(finite_mask):
            X = X[finite_mask]
            y = y[finite_mask]
            groups = [g for g, keep in zip(groups, finite_mask) if keep]
            s_arr = s_arr[finite_mask]
    if return_strides:
        return X, y, groups, s_arr
    return X, y, groups


# ============================================================================
# METRICS, OOF CALIBRATION & GUARD-MODE EVALUATION
# ============================================================================

def compute_metrics(y_true, y_pred):
    """
    Returns (Accuracy, Balanced Accuracy, FAR, FRR) in percentage units.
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
    return acc, 100.0 - 0.5 * (far + frr), far, frr


def compute_eer(y_true, probs):
    """
    Computes Equal Error Rate (EER, where FAR == FRR) directly from the exact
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
    Returns a dict with 'kind', 'scaler', 'model', and model-specific scoring metadata.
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


def calibrate_threshold(y_true, probs, max_far=5.0, warn_on_fallback=False):
    """
    Sweeps candidate thresholds in [0.18, 0.85] (step 0.01) on raw single-window
    Out-Of-Fold scores (used for Ablation A4: No Smoothing) and selects tau
    maximizing Balanced Accuracy subject to OOF FAR <= max_far. If infeasible,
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
        _, bal, far, _ = compute_metrics(y_arr, (p_arr >= th_f).astype(int))
        if far <= max_far_val and (bal > best_sec_bal or (bal == best_sec_bal and far < best_sec_far)):
            best_sec_bal, best_sec_far, best_sec_th = bal, far, th_f
        if far < fb_far or (far == fb_far and bal > fb_bal):
            fb_far, fb_bal, fb_th = far, bal, th_f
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
    independently on every contiguous validation block (resetting the 4-window
    buffer, anomaly counter, and alarm state at every block boundary and idle gap).

    CV block-fragmentation fix: masks out the first (K - 1) = 7 active windows of
    each validation block when computing OOF Steady-State FAR, FRR, and Balanced
    Accuracy because triggering an alarm before counter == K = 8 is mathematically
    impossible. Selects tau* in [0.18, 0.85] (step 0.01) using a 3-tier rule:
      1. Dual-feasible: OOF Steady-State FAR <= max_far (5.0%) AND FRR <= max_frr
         (12.0%, if set) -> maximize Balanced Accuracy (tie-break: lower FAR, FRR).
      2. Usability-protected fallback (when max_frr is set and Tier 1 is empty):
         among candidates with OOF FRR <= max_frr, minimize FAR (tie-break: higher
         Balanced Accuracy).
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
    # Order windows chronologically within each contiguous validation block
    df_ord = pd.DataFrame({"b": b_list, "s": s_arr, "idx": np.arange(n)})
    ord_idx_parts = []
    steady_mask_parts = []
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

    # Guard against tiny synthetic fixtures where every block has <= (K-1) windows
    if not np.any(steady_mask) or len(np.unique(ord_y[steady_mask])) < 2:
        steady_mask = np.ones(n, dtype=bool)
    eval_y = ord_y[steady_mask]
    masked_count = int(np.sum(~steady_mask))
    eval_count = int(np.sum(steady_mask))

    best_dual = None     # (bal, -far, -frr, th, far, frr)
    best_frr_cap = None  # (far, -bal, frr, th, bal, frr)
    fallback = None      # (far, -bal, frr, th, bal, frr)
    for th in np.round(np.arange(0.18, 0.855, 0.01), 2):
        th_f = float(th)
        _, preds = evaluate_guard_mode(ord_b, ord_s, ord_p, th_f)
        _, bal, far, frr = compute_metrics(eval_y, preds[steady_mask])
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


def compute_oof_probs(X_tr, y_tr, g_tr, s_tr, n_splits=5, return_blocks=False, model_kind="mlp"):
    """
    Computes leak-free Out-Of-Fold (OOF) raw window probabilities via Purged 5-Fold
    Contiguous Temporal-Block Cross-Validation:
      - Partitions every training session chronologically into 5 contiguous blocks (0..4).
      - Holds out block k of every session in fold k (preserving exact class ratio).
      - Purges all training windows within +/- 3 raw stride steps of the held-out block
        in the same session and asserts zero raw 20 Hz sample overlap between train/val.
      - Fits StandardScaler and classifier strictly inside each purged training fold.
      - Optionally returns unique per-(session, fold) `oof_block_ids` so Guard-Mode OOF
        calibration resets state cleanly at every validation-block boundary.
    """
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(n_splits, (int, np.integer)) or int(n_splits) < 2:
        raise ValueError(f"n_splits must be an integer >= 2; got {n_splits!r}.")
    n_splits = int(n_splits)
    X_arr = np.asarray(X_tr)
    y_arr = np.asarray(y_tr)
    s_raw = np.asarray(s_tr)
    if s_raw.ndim != 1 or y_arr.ndim != 1:
        raise ValueError(f"y_tr and s_tr must be 1D; got shapes y={y_arr.shape}, s={s_raw.shape}.")
    if len(s_raw) > 0:
        if s_raw.dtype == np.bool_:
            raise ValueError("s_tr must contain finite numeric indices, not booleans.")
        try:
            s_float = s_raw.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"s_tr must contain finite numeric indices: {exc}") from exc
        if not np.all(np.isfinite(s_float)):
            raise ValueError("s_tr passed to compute_oof_probs must be finite.")
        s_arr = s_float.astype(np.int64)
    else:
        s_arr = np.empty(0, dtype=np.int64)
    if not (len(X_arr) == len(y_arr) == len(g_tr) == len(s_arr)):
        raise ValueError(
            f"Mismatched OOF input lengths: X={len(X_arr)}, y={len(y_arr)}, g={len(g_tr)}, s={len(s_arr)}."
        )
    if len(y_arr) == 0:
        empty_p = np.empty(0, dtype=np.float64)
        return (empty_p, []) if return_blocks else empty_p
    if X_arr.ndim != 2:
        raise ValueError(f"X_tr must be a 2D array; got shape {X_arr.shape}.")
    f_ids = np.array([str(g) for g in g_tr])
    df_m = pd.DataFrame({"f": f_ids, "s": s_arr, "idx": np.arange(len(y_arr))})
    fold_ids = np.zeros(len(y_arr), dtype=np.int32)

    for _, sub in df_m.groupby("f", sort=False):
        idxs = sub.sort_values("s", kind="mergesort")["idx"].values
        n = len(idxs)
        fold_ids[idxs] = (np.arange(n) * n_splits) // max(n, 1)

    purge = (WINDOW_SIZE // STRIDE_SIZE) - 1  # 3 overlapping stride steps (1.5 s)
    p_oof = np.full(len(y_arr), 0.5, dtype=np.float64)
    oof_block_ids = [f"{f_ids[i]}::fold{int(fold_ids[i])}" for i in range(len(y_arr))]

    for fold_k in range(n_splits):
        val_i = np.where(fold_ids == fold_k)[0]
        tr_i = np.where(fold_ids != fold_k)[0]
        if len(val_i) == 0 or len(tr_i) == 0:
            continue

        # Exclude boundary training windows whose 2.0 s span touches the validation block
        keep = np.ones(len(tr_i), dtype=bool)
        for vf in set(f_ids[val_i]):
            vs = s_arr[val_i[f_ids[val_i] == vf]]
            keep &= ~(
                (f_ids[tr_i] == vf)
                & (s_arr[tr_i] >= int(vs.min()) - purge)
                & (s_arr[tr_i] <= int(vs.max()) + purge)
            )
        clean_tr = tr_i[keep]

        # Assertion (a): verify zero raw 20 Hz sample overlap between purged train and val
        for vf in set(f_ids[val_i]):
            tr_vf_s = s_arr[clean_tr[f_ids[clean_tr] == vf]]
            val_vf_s = s_arr[val_i[f_ids[val_i] == vf]]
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
            p_oof[val_i] = 0.5
            continue
        if model_kind == "ocsvm":
            if int(np.sum(y_arr[clean_tr] == 1)) == 0:
                p_oof[val_i] = 0.5
                continue
        elif len(np.unique(y_arr[clean_tr])) < 2:
            p_oof[val_i] = 0.5
            continue

        # Fit StandardScaler and model strictly on the purged training partition
        fold_bundle = fit_model_bundle(X_arr[clean_tr], y_arr[clean_tr], model_kind=model_kind)
        p_oof[val_i] = score_model_bundle(fold_bundle, X_arr[val_i])

    return (p_oof, oof_block_ids) if return_blocks else p_oof


def verify_guard_boundary_resets():
    """
    Assertion (b): verifies that `evaluate_guard_mode()` strictly resets its
    4-window smoothing buffer, decaying anomaly counter, and alarm state at
    every session boundary and CV validation-block boundary, clears only the
    4-window smoother while FREEZING counter & alarm state across intra-session
    IDLE gaps, and enforces symmetric decaying recovery (+1/-1 in [0, K]).
    """
    # 9 low windows trigger ALARM at indices 7..8 in block A; intra-session IDLE gap at stride 10 (idx 9)
    # clears the 4-window smoother (sp[9] == 0.40) while FREEZING ALARM (preds[9] == 0);
    # CV block boundary (fold0 -> fold1, idx 10) and session boundary (sessA -> sessB, idx 12) MUST reset fully.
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

    # Verify decaying counter hysteresis: after triggering ALARM (counter=8), 7 high windows
    # decay counter to 1 (still ALARM), and the 8th high window clears counter to 0 (AUTHORIZED).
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
    Computes the unified two-layer evaluation matching ESP32-WROVER online logic
    with ZERO warm-up masking on unseen Track U:
      - Layer 1 (Online 4-window causal smoothed probabilities): ROC-AUC, EER, ROC curve
      - Layer 2 (Full Guard Mode at frozen tau*): Alarm-State Balanced Accuracy,
        Alarm-State FAR, Shared Authorized FRR, and Distinct False-Alarm Episodes.
    """
    sp, preds = evaluate_guard_mode(groups, strides, raw_probs, th)
    y_arr = np.asarray(y_true)
    acc, bal, far, frr = compute_metrics(y_arr, preds)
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


def eval_scores_at_th(y_true, scores, th):
    """
    Aggregates threshold-dependent (at `th`) and threshold-independent (ROC-AUC, EER) metrics.
    """
    th_val = _parse_finite_float(th, "Threshold")

    y_arr = np.asarray(y_true)
    s_arr = np.asarray(scores, dtype=np.float64)
    acc, bal, far, frr = compute_metrics(y_arr, (s_arr >= th_val).astype(int))
    eer, _ = compute_eer(y_arr, s_arr)
    if len(y_arr) > 0 and len(np.unique(y_arr)) >= 2:
        fpr, tpr, _ = roc_curve(y_arr, s_arr)
        auc_val = float(auc(fpr, tpr))
    else:
        auc_val = float("nan")
    return {"acc": acc, "bal": bal, "far": far, "frr": frr, "eer": eer, "auc": auc_val}


def evaluate_guard_mode(groups, strides, raw_probs, th):
    """
    Replays the exact ESP32-WROVER on-device guard state machine over per-window
    probabilities: 4-window causal rolling mean, symmetric decaying anomaly counter
    in [0, K=8] (+1 below active threshold, -1 at/above active threshold), clamped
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
        # Full reset on session or CV validation-block boundary (zero cross-boundary leakage)
        if g != prev_g:
            hist, counter, in_alarm = [], 0, False
        # Intra-session IDLE gap: clear 4-window smoother, FREEZE anomaly counter & alarm latch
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
    Counts distinct buzzer alarm trigger episodes (non-alarm -> ALARM onset transitions)
    for windows matching `target_label` (default `1` = Authorized driver), resetting
    episode state across recording/block boundaries while preserving continuity across
    intra-session IDLE gaps (matching IDLE alarm freeze in `evaluate_guard_mode()`).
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


# ============================================================================
# MINIMALIST PLOTTING FUNCTIONS (4 PUBLICATION-GRADE FIGURES)
# ============================================================================

def _style_minimal_axes(ax, grid_axis="both"):
    """
    Applies a clean white, border-minimal academic plot style.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1e293b", labelsize=9.2)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.6)


def save_minimal_roc(y_cl, sp_cl, cl_res, y_op, sp_op, op_res, out_dir):
    """
    Saves `esp32_roc_curve.png` plotting Layer 1 (online 4-window smoothed)
    Closed-Set and Open-Set ROC curves on unseen Track U with marked Equal Error
    Rate (EER) operating points along FAR == FRR.
    """
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.plot([0, 1], [1, 0], color="#cbd5e1", linestyle=":", linewidth=0.9, label="EER Line (FAR = FRR)")

    fpr_c, tpr_c, _ = roc_curve(y_cl, sp_cl)
    cl_eer = cl_res["eer"] / 100.0
    ax.plot(
        fpr_c, tpr_c, color="#0f172a", linewidth=2.0,
        label=f"Closed-Set (AUC = {cl_res['auc']:.3f}, EER = {cl_res['eer']:.1f}%)",
    )
    ax.scatter(
        [cl_eer], [1.0 - cl_eer], color="#0f172a", edgecolor="white",
        s=46, linewidth=1.1, zorder=5,
    )

    if op_res is not None and y_op is not None:
        fpr_o, tpr_o, _ = roc_curve(y_op, sp_op)
        op_eer = op_res["eer"] / 100.0
        ax.plot(
            fpr_o, tpr_o, color="#64748b", linestyle="-.", linewidth=2.0,
            label=f"Open-Set (AUC = {op_res['auc']:.3f}, EER = {op_res['eer']:.1f}%)",
        )
        ax.scatter(
            [op_eer], [1.0 - op_eer], color="#64748b", edgecolor="white",
            s=46, linewidth=1.1, zorder=5,
        )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Acceptance Rate (FAR)", fontsize=10, color="#0f172a")
    ax.set_ylabel("True Verification Rate (1 − FRR)", fontsize=10, color="#0f172a")
    ax.set_title("Online 4-Window ROC Curves on Unseen Track U", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    _style_minimal_axes(ax, "both")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    plt.tight_layout()

    path = os.path.join(out_dir, "esp32_roc_curve.png")
    plt.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _fit_eval_variant(
    X_tr, y_tr, g_tr, s_tr,
    X_cl, y_cl, g_cl, s_cl,
    X_op=None, y_op=None, g_op=None, s_op=None,
):
    """
    Trains, Guard-Mode OOF-calibrates (with (K-1)=7 CV block warm-up mask), and
    evaluates a single pipeline ablation configuration under the unified two-layer
    online ESP32 Guard-Mode protocol (no warm-up masking on Track U).
    """
    bundle = fit_model_bundle(X_tr, y_tr, model_kind="mlp")
    p_oof, oof_blocks = compute_oof_probs(X_tr, y_tr, g_tr, s_tr, return_blocks=True, model_kind="mlp")
    th = calibrate_guard_threshold(y_tr, oof_blocks, s_tr, p_oof, warn_on_fallback=False)
    p_cl = score_model_bundle(bundle, X_cl)
    rc = evaluate_unified_two_layer(g_cl, s_cl, y_cl, p_cl, th)
    ro = None
    if X_op is not None and y_op is not None and len(X_op) > 0 and len(np.unique(y_op)) >= 2:
        p_op = score_model_bundle(bundle, X_op)
        ro = evaluate_unified_two_layer(g_op, s_op, y_op, p_op, th)
    return rc, ro


def run_ablation_study(
    train_df, closed_df, open_df,
    X_tr, y_tr, g_tr, s_tr,
    X_cl, y_cl, g_cl, s_cl,
    X_op, y_op, g_op, s_op,
    p_cl, p_op, single_th,
    cl_res, op_res, out_dir,
):
    """
    Executes the four targeted pipeline ablations (A1-A4) under the unified
    ESP32 Guard-Mode protocol, prints a comparison table, and exports
    `esp32_ablation_study.png`:
      - A1: Remove derivative features (d_steering, d_throttle, steering reversals)
      - A2: Remove track isolation (strictly post-hoc diagnostic run after final evaluation
            to quantify route-leakage inflation; never used for model weights or thresholds)
      - A3: Disable control-only idle filtering
      - A4: Bypass temporal decision smoothing & K=8 streak (raw single 2.0 s window)
    """
    has_open = op_res is not None and X_op is not None

    # A1: Remove derivative features
    a1_cl, a1_op = _fit_eval_variant(
        X_tr[:, RAW_ONLY_INDICES], y_tr, g_tr, s_tr,
        X_cl[:, RAW_ONLY_INDICES], y_cl, g_cl, s_cl,
        X_op[:, RAW_ONLY_INDICES] if has_open else None, y_op, g_op, s_op,
    )

    # A2: Remove track isolation (mix first half of Closed-Set Track U sessions into training)
    purge = (WINDOW_SIZE // STRIDE_SIZE) - 1
    cl_m = pd.DataFrame({"g": [str(g) for g in g_cl], "i": np.arange(len(y_cl))})
    m_tr, m_te = [], []
    for _, sub in cl_m.groupby("g", sort=False):
        idx = sub["i"].values
        if len(idx) <= 2 * purge + 1:
            m_te.extend(idx)
            continue
        mid = len(idx) // 2
        m_tr.extend(idx[: mid - purge])
        m_te.extend(idx[mid + purge :])
    m_tr, m_te = np.array(m_tr, dtype=np.int32), np.array(m_te, dtype=np.int32)

    if has_open:
        op_m = pd.DataFrame({"g": [str(g) for g in g_op], "i": np.arange(len(y_op))})
        o_te = []
        for _, sub in op_m.groupby("g", sort=False):
            idx = sub["i"].values
            if len(idx) <= 2 * purge + 1:
                o_te.extend(idx)
                continue
            o_te.extend(idx[len(idx) // 2 + purge :])
        o_te = np.array(o_te, dtype=np.int32)
        X_op_a2, y_op_a2 = X_op[o_te], y_op[o_te]
        g_op_a2, s_op_a2 = [g_op[i] for i in o_te], s_op[o_te]
    else:
        X_op_a2 = y_op_a2 = g_op_a2 = s_op_a2 = None

    a2_cl, a2_op = _fit_eval_variant(
        np.vstack([X_tr, X_cl[m_tr]]),
        np.concatenate([y_tr, y_cl[m_tr]]),
        list(g_tr) + [f"mix::{g_cl[i]}" for i in m_tr],
        np.concatenate([s_tr, s_cl[m_tr]]),
        X_cl[m_te], y_cl[m_te], [g_cl[i] for i in m_te], s_cl[m_te],
        X_op_a2, y_op_a2, g_op_a2, s_op_a2,
    )

    # A3: Disable idle filtering (include stationary windows)
    X_tr3, y_tr3, g_tr3, s_tr3 = extract_windows(train_df, return_strides=True, filter_idle=False)
    X_cl3, y_cl3, g_cl3, s_cl3 = extract_windows(closed_df, return_strides=True, filter_idle=False)
    if open_df is not None and has_open:
        X_op3, y_op3, g_op3, s_op3 = extract_windows(open_df, return_strides=True, filter_idle=False)
    else:
        X_op3 = y_op3 = g_op3 = s_op3 = None
    a3_cl, a3_op = _fit_eval_variant(
        X_tr3, y_tr3, g_tr3, s_tr3,
        X_cl3, y_cl3, g_cl3, s_cl3,
        X_op3, y_op3, g_op3, s_op3,
    )

    # A4: Bypass temporal decision smoothing & K=8 streak (raw single-window OOF threshold)
    a4_cl = eval_scores_at_th(y_cl, p_cl, single_th)
    a4_op = eval_scores_at_th(y_op, p_op, single_th) if (has_open and p_op is not None) else None

    rows = [
        ("Full Pipeline (Guard)", cl_res, op_res),
        ("A1: No Derivatives", a1_cl, a1_op),
        ("A2: Mix Track U", a2_cl, a2_op),
        ("A3: No Idle Filter", a3_cl, a3_op),
        ("A4: No Smoothing", a4_cl, a4_op),
    ]

    print("\nAblation Study on Unseen Track U (Unified Guard Mode: 4-Win + K=8 + +0.10)")
    print("-" * 88)
    print(f"{'Configuration':<23} | {'Cl. BalAcc':<10} | {'Cl. FAR':<8} | {'Cl. FRR':<8} | {'Cl. AUC':<7} | {'Op. BalAcc':<10} | {'Op. AUC'}")
    print("-" * 88)
    for name, rc, ro in rows:
        ob = f"{ro['bal']:>8.1f}%" if ro else "     N/A "
        oa = f"{ro['auc']:>6.3f}" if ro else "   N/A"
        print(f"{name:<23} | {rc['bal']:>8.1f}%  | {rc['far']:>6.1f}%  | {rc['frr']:>6.1f}%  | {rc['auc']:>7.3f} | {ob}  | {oa}")
    print("-" * 88)

    # Minimalist horizontal bar chart comparing Closed-Set and Open-Set Balanced Accuracy
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    labels = [r[0] for r in rows][::-1]
    cl_vals = [r[1]["bal"] for r in rows][::-1]
    y_pos = np.arange(len(labels))

    if has_open and all(r[2] is not None for r in rows):
        op_vals = [r[2]["bal"] for r in rows][::-1]
        h = 0.34
        b1 = ax.barh(y_pos + h / 2, cl_vals, h, color="#0f172a", label="Closed-Set")
        b2 = ax.barh(y_pos - h / 2, op_vals, h, color="#94a3b8", label="Open-Set")
        for b in list(b1) + list(b2):
            w = b.get_width()
            ax.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.2, color="#1e293b")
    else:
        b1 = ax.barh(y_pos, cl_vals, 0.45, color="#0f172a", label="Closed-Set")
        for b in b1:
            w = b.get_width()
            ax.text(w + 1.0, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, color="#1e293b")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Balanced Accuracy (%)", fontsize=9.8, color="#0f172a")
    ax.set_title("Pipeline Ablation Analysis (Track U)", fontsize=10.8, fontweight="bold", color="#0f172a", pad=22)
    _style_minimal_axes(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.8)
    plt.tight_layout()

    path = os.path.join(out_dir, "esp32_ablation_study.png")
    plt.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _console_safe_text(text):
    """
    Returns text safe for the active stdout encoding (falling back from Greek
    delta to ASCII 'd' if stdout cannot be reconfigured to UTF-8).
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except UnicodeEncodeError:
        safe = text.replace("\u0394", "d")
        return safe.encode(enc, errors="replace").decode(enc, errors="replace")
    except LookupError:
        return text.replace("\u0394", "d").encode("ascii", errors="replace").decode("ascii")


def run_feature_importance(nn_model, scaler, closed_df, open_df, out_dir):
    """
    Quantifies relative ROC-AUC permutation importance across all 16 behavioral control
    features on deduplicated unseen Track U sessions and saves `esp32_feature_importance.png`.
    """
    # Deduplicate shared Authorized Track U sessions so each Track U recording is weighted once
    if open_df is not None:
        if "_file_id" in closed_df.columns and "_file_id" in open_df.columns:
            seen_ids = set(closed_df["_file_id"].unique())
            extra_open = open_df[~open_df["_file_id"].isin(seen_ids)]
        else:
            extra_open = open_df[open_df["is_authorized"] == 0]
        combined = pd.concat([closed_df, extra_open], ignore_index=True)
    else:
        combined = closed_df.copy()

    X_u, y_u, _ = extract_windows(combined, filter_idle=True)
    if len(X_u) == 0 or len(np.unique(y_u)) < 2:
        raise ValueError("Feature importance requires active windows from both authorized (1) and unauthorized (0) classes.")
    perm = permutation_importance(nn_model, scaler.transform(X_u), y_u, scoring="roc_auc", n_repeats=20, random_state=42)
    imp = np.maximum(0.0, perm.importances_mean)
    shares = (imp / (float(np.sum(imp)) or 1.0)) * 100.0
    order = np.argsort(shares)[::-1]

    print("\n16-D Feature Importance on Unseen Track U")
    print("-" * 84)
    print(f"{'Rank':<5} | {'Feature':<26} | {'Category':<30} | {'Share (%)'}")
    print("-" * 84)
    cat_sum = {}
    for rk, idx in enumerate(order, 1):
        fn, fc = FEATURE_SPECS[idx]
        cat_sum[fc] = cat_sum.get(fc, 0.0) + float(shares[idx])
        print(f"{rk:<5d} | {_console_safe_text(fn):<26} | {_console_safe_text(fc):<30} | {shares[idx]:>6.1f}%")
    print("-" * 84)
    print("Category Totals: " + " | ".join(f"{k}: {v:.1f}%" for k, v in sorted(cat_sum.items(), key=lambda kv: -kv[1])))

    palette = {
        "Control-Transition Sharpness": "#0f172a",
        "Control Actuation Intensity": "#475569",
        "Control Rhythm & Occupancy": "#94a3b8",
    }
    p_ord = order[::-1]
    vals = shares[p_ord]
    y_pos = np.arange(len(p_ord))

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.barh(y_pos, vals, height=0.64, color=[palette[FEATURE_SPECS[i][1]] for i in p_ord])
    max_v = max(float(np.max(vals)), 5.0)
    for i, v in enumerate(vals):
        ax.text(v + max_v * 0.018, i, f"{v:.1f}%", va="center", fontsize=8.0, color="#1e293b")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_SPECS[i][0] for i in p_ord], fontsize=8.8)
    ax.set_xlim(0, max_v * 1.15)
    ax.set_xlabel("Relative ROC-AUC Importance (%)", fontsize=9.8, color="#0f172a")
    ax.set_title("16-D Behavioral Control Feature Importance", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    _style_minimal_axes(ax, "x")
    ax.legend(
        handles=[Patch(facecolor=c, label=k) for k, c in palette.items()],
        loc="lower right", frameon=False, fontsize=8.0,
    )
    plt.tight_layout()

    path = os.path.join(out_dir, "esp32_feature_importance.png")
    plt.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def _is_float32_safe_stream(ctrl3):
    """
    Returns True if 3-channel controls [throttle, brake, steering] and their 20 Hz
    first-order backward differences remain finite after conversion to IEEE 754 float32.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        c64 = np.asarray(ctrl3, dtype=np.float64)
        if not np.all(np.isfinite(c64)):
            return False
        c32 = c64.astype(np.float32)
        if not np.all(np.isfinite(c32)):
            return False
        if len(c64) > 1:
            dt = 1.0 / SAMPLING_RATE_HZ
            d_th = ((c64[1:, 0] - c64[:-1, 0]) / dt).astype(np.float32)
            d_st = ((c64[1:, 2] - c64[:-1, 2]) / dt).astype(np.float32)
            if not (np.all(np.isfinite(d_th)) and np.all(np.isfinite(d_st))):
                return False
    return True


def _collect_blind_active_slices(df_sub, n_samples):
    """
    Extracts all non-overlapping contiguous active driving segments of length `n_samples`
    using ONLY the control-only idle filter (100% model-free, zero cherry-picking).
    """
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
                seg32_ok = np.all(np.isfinite(seg)) and np.all(np.isfinite(seg.astype(np.float32)))
            if not seg32_ok or not _is_float32_safe_stream(seg[:, :3]):
                pos += STRIDE_SIZE
                continue
            has_idle = any(_is_idle(seg[w0 : w0 + WINDOW_SIZE]) for w0 in range(0, n_samples - WINDOW_SIZE + 1, STRIDE_SIZE))
            if not has_idle:
                slices.append(seg[:, :3].copy())
                pos += n_samples  # Non-overlapping chronological advance
            else:
                pos += STRIDE_SIZE

    if not slices:
        # Fallback to the first single session with enough float32-finite rows (never splicing across files)
        for _, grp in grouped:
            if grp.empty:
                continue
            if "timestamp_s" in grp.columns:
                grp = grp.sort_values("timestamp_s", kind="mergesort")
            if len(grp) >= n_samples:
                cand = grp.iloc[:n_samples][["throttle", "brake", "steering"]].to_numpy(dtype=np.float64).copy()
                if _is_float32_safe_stream(cand):
                    slices.append(cand)
                    break
    return slices


def _stream_pt(controls_3ch, nn_model, scaler, th, seam_indices=(), score_bundle=None):
    """
    Simulates real-time 20 Hz ESP32-WROVER guard execution continuously across a raw
    3-channel [throttle, brake, steering] stream without resetting state at takeover.
    Optional `seam_indices` zero the first-order control derivatives at synthetic
    recording splice boundaries so unrelated segment jumps do not inject fake spikes.
    Accepts either `(nn_model, scaler)` or a `score_bundle` from `fit_model_bundle()`.
    """
    dt = 1.0 / SAMPLING_RATE_HZ
    c1 = list(nn_model.classes_).index(1) if score_bundle is None else None
    c64 = np.asarray(controls_3ch, dtype=np.float64)
    n = len(c64)
    s5 = np.zeros((n, 5), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        if n > 0:
            s5[:, :3] = c64.astype(np.float32)
        if n > 1:
            s5[1:, 3] = ((c64[1:, 0] - c64[:-1, 0]) / dt).astype(np.float32)
            s5[1:, 4] = ((c64[1:, 2] - c64[:-1, 2]) / dt).astype(np.float32)
    for seam in seam_indices:
        if 0 <= seam < n:
            s5[seam, 3] = 0.0
            s5[seam, 4] = 0.0

    # Collect valid windows first and batch-score active windows for fast parity across all models
    events = []  # ("IDLE", t) or ("ACTIVE", t, feat_row_idx)
    active_fvs = []
    with np.errstate(over="ignore", invalid="ignore"):
        for end_i in range(WINDOW_SIZE, n + 1, STRIDE_SIZE):
            w = s5[end_i - WINDOW_SIZE : end_i]
            if not np.all(np.isfinite(w)):
                continue
            if _is_idle(w):
                events.append(("IDLE", end_i / SAMPLING_RATE_HZ, -1))
                continue
            raw_fv = np.array(_window_vec_16(w), dtype=np.float32)
            if not np.all(np.isfinite(raw_fv)):
                continue
            events.append(("ACTIVE", end_i / SAMPLING_RATE_HZ, len(active_fvs)))
            active_fvs.append(raw_fv)

    active_probs = {}
    if active_fvs:
        X_act = np.vstack(active_fvs)
        with np.errstate(over="ignore", invalid="ignore"):
            if score_bundle is not None:
                X_s = score_bundle["scaler"].transform(X_act)
                valid_rows = np.all(np.isfinite(X_s), axis=1)
                if np.any(valid_rows):
                    if score_bundle["kind"] == "ocsvm":
                        raw_d = score_bundle["model"].decision_function(X_s[valid_rows]) / score_bundle["d_scale"]
                        probs_valid = 1.0 / (1.0 + np.exp(-np.clip(raw_d, -LOGIT_CLIP_BOUND, LOGIT_CLIP_BOUND)))
                    else:
                        probs_valid = score_bundle["model"].predict_proba(X_s[valid_rows])[:, score_bundle["c1"]]
                    for r_idx, p_val in zip(np.where(valid_rows)[0], probs_valid):
                        if np.isfinite(p_val):
                            active_probs[int(r_idx)] = float(p_val)
            else:
                X_s = scaler.transform(X_act)
                valid_rows = np.all(np.isfinite(X_s), axis=1)
                if np.any(valid_rows):
                    probs_valid = nn_model.predict_proba(X_s[valid_rows])[:, c1]
                    for r_idx, p_val in zip(np.where(valid_rows)[0], probs_valid):
                        if np.isfinite(p_val):
                            active_probs[int(r_idx)] = float(p_val)

    times, smooth_p, states = [], [], []
    hist, counter, in_alarm = [], 0, False
    for kind, t_val, f_idx in events:
        if kind == "IDLE":
            # Clear 4-window smoother across stops while FREEZING anomaly counter & alarm latch
            hist = []
            times.append(t_val)
            smooth_p.append(0.5)
            states.append("IDLE")
            continue
        rp = active_probs.get(f_idx)
        if rp is None:
            continue
        times.append(t_val)
        hist.append(rp)
        if len(hist) > GUARD_SMOOTH_LEN:
            hist.pop(0)
        sp = sum(hist) / len(hist)
        smooth_p.append(sp)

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

    return np.array(times), np.array(smooth_p), states


def evaluate_handoff_trials(
    closed_df, open_df, nn_model, scaler, th,
    auth_sec=15.0, imp_sec=20.0, return_sec=15.0,
    score_bundle=None,
):
    """
    Runs unbiased chronological blind mid-drive handoff trials (Authorized -> Impostor
    -> Authorized) across all non-overlapping active Track U slices without resetting
    Guard-Mode state at takeover. Returns `(stats, median_trial, t_takeover, t_return)`.
    """
    min_phase_sec = WINDOW_SIZE / SAMPLING_RATE_HZ
    min_ret_sec = STRIDE_SIZE / SAMPLING_RATE_HZ
    auth_sec_val = _parse_finite_float(auth_sec, "auth_sec")
    imp_sec_val = _parse_finite_float(imp_sec, "imp_sec")
    return_sec_val = _parse_finite_float(return_sec, "return_sec")
    th_val = _parse_finite_float(th, "th")
    if (
        not (0.0 < th_val < 1.0)
        or auth_sec_val < min_phase_sec
        or imp_sec_val < min_phase_sec
        or return_sec_val < min_ret_sec
    ):
        raise ValueError(
            f"Handoff durations must be finite with auth_sec>={min_phase_sec}, "
            f"imp_sec>={min_phase_sec}, return_sec>={min_ret_sec}, and 0<th<1; "
            f"got ({auth_sec}, {imp_sec}, {return_sec}, th={th})."
        )

    n_auth = int(round(auth_sec_val * SAMPLING_RATE_HZ))
    n_imp = int(round(imp_sec_val * SAMPLING_RATE_HZ))
    n_ret = int(round(return_sec_val * SAMPLING_RATE_HZ))
    th = th_val
    t_takeover = n_auth / SAMPLING_RATE_HZ
    t_return = (n_auth + n_imp) / SAMPLING_RATE_HZ

    auth_slices = _collect_blind_active_slices(closed_df[closed_df["is_authorized"] == 1], max(n_auth, n_ret))
    closed_imp_slices = _collect_blind_active_slices(closed_df[closed_df["is_authorized"] == 0], n_imp)
    open_imp_slices = (
        _collect_blind_active_slices(open_df[open_df["is_authorized"] == 0], n_imp)
        if open_df is not None
        else []
    )
    imp_entries = [("closed", sl) for sl in closed_imp_slices] + [("open", sl) for sl in open_imp_slices]

    if not auth_slices or not imp_entries:
        return None, None, t_takeover, t_return

    n_trials = len(imp_entries)
    trials = []
    for k in range(n_trials):
        cohort, imp_sl = imp_entries[k]
        a1 = auth_slices[k % len(auth_slices)][:n_auth]
        imp = imp_sl[:n_imp]
        a2 = auth_slices[(k + 1) % len(auth_slices)][:n_ret]
        stream = np.vstack([a1, imp, a2])
        times, smooth_p, states = _stream_pt(
            stream, nn_model, scaler, th,
            seam_indices=(len(a1), len(a1) + len(imp)),
            score_bundle=score_bundle,
        )
        if len(times) == 0:
            continue

        clean_p1 = not any(times[i] <= t_takeover and states[i] == "ALARM" for i in range(len(times)))
        pre_to_idx = [i for i in range(len(times)) if times[i] <= t_takeover]
        al_at_takeover = bool(pre_to_idx and states[pre_to_idx[-1]] == "ALARM")
        alarm_idx = (
            [i for i in range(len(times)) if t_takeover < times[i] <= t_return and states[i] == "ALARM"]
            if not al_at_takeover
            else []
        )
        t_alarm = float(times[alarm_idx[0]]) if alarm_idx else None
        latency = (t_alarm - t_takeover) if t_alarm is not None else None

        pre_ret_idx = [i for i in range(len(times)) if times[i] <= t_return]
        al_at_return = bool(pre_ret_idx and states[pre_ret_idx[-1]] == "ALARM")
        clear_idx = (
            [i for i in range(len(times)) if times[i] > t_return and states[i] == "AUTHORIZED"]
            if (t_alarm is not None and al_at_return)
            else []
        )
        t_clear = float(times[clear_idx[0]]) if clear_idx else None
        clear_lat = (t_clear - t_return) if t_clear is not None else None

        trials.append((
            latency, t_alarm, alarm_idx[0] if alarm_idx else None,
            clear_lat, t_clear, clear_idx[0] if clear_idx else None,
            clean_p1, al_at_takeover, times, smooth_p, states, cohort,
        ))

    if not trials:
        return None, None, t_takeover, t_return

    def _summarize_cohort(cohort_trials):
        c_elig = [tr for tr in cohort_trials if not tr[7]]
        c_det = [tr for tr in c_elig if tr[0] is not None]
        c_lats = [tr[0] for tr in c_det]
        return {
            "median_s": float(np.median(c_lats)) if c_lats else None,
            "mean_s": float(np.mean(c_lats)) if c_lats else None,
            "detected": len(c_det),
            "total": len(c_elig),
            "pre_alarmed": len(cohort_trials) - len(c_elig),
        }

    closed_stats = _summarize_cohort([tr for tr in trials if tr[11] == "closed"])
    open_stats = _summarize_cohort([tr for tr in trials if tr[11] == "open"]) if open_df is not None else None

    eligible = [tr for tr in trials if not tr[7]]
    detected = [tr for tr in eligible if tr[0] is not None]
    pre_alarmed = len(trials) - len(eligible)
    if detected:
        detected.sort(key=lambda tr: tr[0])
        med_lat = float(np.median([tr[0] for tr in detected]))
        with_return = [tr for tr in detected if tr[3] is not None and tr[6]]
        if not with_return:
            with_return = [tr for tr in detected if tr[3] is not None]
        if with_return:
            median_trial = min(with_return, key=lambda tr: abs(tr[0] - med_lat))
        else:
            median_trial = detected[len(detected) // 2]
        latencies = [tr[0] for tr in detected]
        clear_lats = [tr[3] for tr in detected if tr[3] is not None]
        stats = {
            "median_s": med_lat,
            "mean_s": float(np.mean(latencies)),
            "clear_median_s": float(np.median(clear_lats)) if clear_lats else None,
            "detected": len(detected),
            "total": len(eligible),
            "pre_alarmed": pre_alarmed,
            "closed": closed_stats,
            "open": open_stats,
        }
    else:
        median_trial = eligible[0] if eligible else trials[0]
        stats = {
            "median_s": None,
            "mean_s": None,
            "clear_median_s": None,
            "detected": 0,
            "total": len(eligible),
            "pre_alarmed": pre_alarmed,
            "closed": closed_stats,
            "open": open_stats,
        }
    return stats, median_trial, t_takeover, t_return


def save_minimal_handoff_pt(
    closed_df, open_df, nn_model, scaler, th, out_dir,
    auth_sec=15.0, imp_sec=20.0, return_sec=15.0,
    filename="esp32_live_handoff_pt.png",
):
    """
    Evaluates unbiased mid-drive takeover detection latency and owner-return recovery
    across all non-overlapping blind chronological active segments on Track U and
    plots the representative median-latency trial (with generalized decision threshold
    tau* and unlock hysteresis threshold tau_unlock lines) to `filename`.
    """
    stats, median_trial, t_takeover, t_return = evaluate_handoff_trials(
        closed_df, open_df, nn_model, scaler, th,
        auth_sec=auth_sec, imp_sec=imp_sec, return_sec=return_sec,
    )
    if stats is None or median_trial is None:
        return None, None

    th = float(th)
    th_unlock = max(th, min(th + GUARD_HYSTERESIS, GUARD_UNLOCK_CAP))
    has_hysteresis = (th_unlock > th + 1e-6)

    latency, t_alarm, al_i, clear_lat, t_clear, cl_i, _, _, times, smooth_p, states, _ = median_trial
    t_start, t_end = float(times[0]), float(times[-1])

    # Publication-grade minimalist 3-phase p-bar(t) trace: Authorized -> Impostor -> Authorized
    fig, ax = plt.subplots(figsize=(7.6, 3.8))

    # Top regime strip cleanly labeling who is currently in control of each segment
    bar_y0, bar_y1 = 1.055, 1.155
    bar_mid = 0.5 * (bar_y0 + bar_y1)
    regimes = [
        (t_start, t_takeover, "Authorized Driver", "#f1f5f9", "#1e293b"),
        (t_takeover, t_return, "Impostor Driver", "#fee2e2", "#991b1b"),
        (t_return, t_end, "Authorized Driver", "#f1f5f9", "#1e293b"),
    ]
    for x0, x1, label, bg_col, txt_col in regimes:
        ax.add_patch(plt.Rectangle((x0, bar_y0), x1 - x0, bar_y1 - bar_y0,
                                   facecolor=bg_col, edgecolor="none", zorder=1))
        ax.text(0.5 * (x0 + x1), bar_mid, label, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=txt_col, zorder=5)

    # Shade sub-threshold region as Alert Zone and hysteresis band [tau*, tau_unlock]
    ax.axhspan(0.0, th, color="#ef4444", alpha=0.075, zorder=0)
    if has_hysteresis:
        ax.axhspan(th, th_unlock, color="#059669", alpha=0.045, zorder=0)
    ax.fill_between(
        times, smooth_p, th, where=(smooth_p <= th), interpolate=True,
        color="#ef4444", alpha=0.16, zorder=2,
    )
    ax.axhline(th, color="#b91c1c", linestyle="--", linewidth=1.15, alpha=0.78, zorder=3)
    if has_hysteresis:
        ax.axhline(th_unlock, color="#047857", linestyle="-.", linewidth=1.15, alpha=0.82, zorder=3)

    # Generalized symbolic threshold labels (no numeric threshold values displayed)
    lbl_x = t_start + 0.6
    if has_hysteresis:
        # Place Unlock Threshold above tau_unlock and Decision Threshold below tau* to prevent any overlap
        if th_unlock <= 0.96:
            ax.text(
                lbl_x, th_unlock + 0.018, r"Unlock Threshold ($\tau_{\mathrm{unlock}}$)",
                ha="left", va="bottom", fontsize=7.9, fontweight="medium", color="#047857", alpha=0.92,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.82), zorder=6,
            )
        else:
            ax.text(
                lbl_x, th_unlock - 0.018, r"Unlock Threshold ($\tau_{\mathrm{unlock}}$)",
                ha="left", va="top", fontsize=7.9, fontweight="medium", color="#047857", alpha=0.92,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.82), zorder=6,
            )

        if th >= 0.22:
            ax.text(
                lbl_x, th - 0.018, r"Decision Threshold ($\tau^*$)",
                ha="left", va="top", fontsize=7.9, fontweight="medium", color="#991b1b", alpha=0.90,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.78), zorder=6,
            )
            ax.text(
                lbl_x, 0.045, "Alert Zone",
                ha="left", va="bottom", fontsize=8.3, fontweight="bold", color="#b91c1c", alpha=0.82,
                zorder=5,
            )
        else:
            ax.text(
                lbl_x, th - 0.015, r"Decision Threshold ($\tau^*$)",
                ha="left", va="top", fontsize=7.9, fontweight="medium", color="#991b1b", alpha=0.90,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.78), zorder=6,
            )
            ax.text(
                t_end - 0.6, 0.035, "Alert Zone",
                ha="right", va="bottom", fontsize=8.3, fontweight="bold", color="#b91c1c", alpha=0.82,
                zorder=5,
            )
    else:
        ax.text(
            lbl_x, th - 0.020, r"Decision / Unlock Threshold ($\tau^* = \tau_{\mathrm{unlock}}$)",
            ha="left", va="top", fontsize=7.9, fontweight="medium", color="#991b1b", alpha=0.90,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.80), zorder=6,
        )
        ax.text(
            lbl_x, 0.045, "Alert Zone",
            ha="left", va="bottom", fontsize=8.3, fontweight="bold", color="#b91c1c", alpha=0.82,
            zorder=5,
        )

    # Vertical phase dividers
    ax.axvline(t_takeover, ymin=0.0, ymax=1.0, color="#64748b", linestyle=":", linewidth=1.15, zorder=3)
    ax.axvline(t_return, ymin=0.0, ymax=1.0, color="#64748b", linestyle=":", linewidth=1.15, zorder=3)

    # Main confidence trajectory p-bar(t)
    ax.plot(times, smooth_p, color="#0f172a", linewidth=2.1, zorder=4)

    # Highlight active buzzer-alert segment cleanly along the curve (meeting the Cleared dot seamlessly)
    alarm_mask = np.array([st == "ALARM" for st in states], dtype=bool)
    if np.any(alarm_mask):
        alarm_draw = alarm_mask.copy()
        for idx in range(len(states) - 1):
            if states[idx] == "ALARM" and states[idx + 1] == "AUTHORIZED":
                alarm_draw[idx + 1] = True
        p_alarm_curve = np.where(alarm_draw, smooth_p, np.nan)
        ax.plot(times, p_alarm_curve, color="#dc2626", linewidth=2.3, zorder=5)

    # Clean Alert trigger marker (no elapsed-time text)
    if t_alarm is not None and al_i is not None:
        p_al = float(smooth_p[al_i])
        ax.scatter([t_alarm], [p_al], color="#dc2626", edgecolor="white", linewidth=1.0, s=56, zorder=7)
        al_tx = max(t_takeover + 0.8, t_alarm - 1.2) if (t_alarm - t_takeover) > 4.0 else t_alarm + 1.2
        al_ty = min(th - 0.06, p_al + 0.14) if p_al < th - 0.14 else max(0.05, p_al - 0.14)
        ax.annotate(
            "Alert",
            xy=(t_alarm, p_al),
            xytext=(al_tx, al_ty),
            ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#dc2626",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fca5a5", linewidth=0.8, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#dc2626", lw=0.9, shrinkA=2, shrinkB=4),
            zorder=8,
        )

    # Clean Recovery / Cleared marker (no elapsed-time text, kept clear of tau_unlock)
    if t_clear is not None and cl_i is not None:
        p_cl_val = float(smooth_p[cl_i])
        ax.scatter([t_clear], [p_cl_val], color="#059669", edgecolor="white", linewidth=1.0, s=56, zorder=7)
        cl_tx = max(t_start + 0.5, min(t_end - 2.8, t_clear + 4.2))
        cl_ty = (
            max(th_unlock + 0.07, min(0.86, p_cl_val - 0.10))
            if p_cl_val > 0.72
            else min(0.95, max(th_unlock + 0.07, p_cl_val + 0.12))
        )
        ax.annotate(
            "Cleared",
            xy=(t_clear, p_cl_val),
            xytext=(cl_tx, cl_ty),
            ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#059669",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#6ee7b7", linewidth=0.8, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#059669", lw=0.9, shrinkA=2, shrinkB=4),
            zorder=8,
        )

    ax.set_xlim(t_start, t_end)
    ax.set_ylim(0.0, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Time $t$ (s)", fontsize=9.8, fontweight="medium", color="#0f172a", labelpad=6)
    ax.set_ylabel(r"Authorization Confidence $\bar{p}(t)$", fontsize=9.8, fontweight="medium", color="#0f172a", labelpad=6)
    _style_minimal_axes(ax, "y")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["left"].set_bounds(0.0, 1.0)
    plt.tight_layout()

    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path, stats


# ============================================================================
# C++17 HEADER EXPORT FOR ESP32 FLASH (4.38 KiB / 4,484 BYTES)
# ============================================================================

def _fmt_cpp_array(arr, name, per_line=8):
    """
    Formats a NumPy array as a row-major C++17 `constexpr float[]` literal.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        flat = np.asarray(arr, dtype=np.float32).ravel()
    if not np.all(np.isfinite(flat)):
        raise ValueError(f"Non-finite value encountered while exporting C++ array '{name}'.")
    lines = [f"constexpr float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + per_line])
        lines.append(f"    {chunk}{',' if (i + per_line) < len(flat) else ''}")
    lines.append("};")
    return "\n".join(lines)


def export_esp32_header(nn_model, scaler, locked_th, single_th, auth_driver, header_path):
    """
    Serializes StandardScaler parameters (32 float32) and MLP weights/biases
    (1,089 float32; total 1,121 float32 = 4,484 bytes = 4.38 KiB) into a
    self-contained C++17 header compiled directly into ESP32-WROVER Flash memory.
    """
    if len(nn_model.coefs_) != 3 or len(nn_model.intercepts_) != 3:
        raise ValueError(
            f"DrivePrintTinyML.h expects a 2-hidden-layer MLP (3 weight matrices); got {len(nn_model.coefs_)}."
        )
    if list(getattr(nn_model, "classes_", [])) != [0, 1]:
        raise ValueError(
            f"Exported MLP must have binary classes [0, 1]; got {list(getattr(nn_model, 'classes_', []))}."
        )
    if getattr(nn_model, "activation", "relu") != "relu" or getattr(nn_model, "out_activation_", "logistic") != "logistic":
        raise ValueError(
            f"Exported MLP must use ReLU hidden activation and logistic output; "
            f"got ({getattr(nn_model, 'activation', None)}, {getattr(nn_model, 'out_activation_', None)})."
        )
    locked_th_val = _parse_finite_float(locked_th, "locked_th")
    single_th_val = _parse_finite_float(single_th, "single_th")
    if not (0.0 < locked_th_val < 1.0):
        raise ValueError(f"locked_th must be finite and strictly inside (0, 1); got {locked_th}.")
    if not (0.0 < single_th_val < 1.0):
        raise ValueError(f"single_th must be finite and strictly inside (0, 1); got {single_th}.")
    locked_th_str = f"{locked_th_val:.6f}"
    single_th_str = f"{single_th_val:.6f}"
    if not (0.0 < float(np.float32(float(locked_th_str))) < 1.0):
        raise ValueError(
            f"locked_th rounds to '{locked_th_str}f' outside strict (0, 1) bounds at 6 decimal places; got {locked_th}."
        )
    if not (0.0 < float(np.float32(float(single_th_str))) < 1.0):
        raise ValueError(
            f"single_th rounds to '{single_th_str}f' outside strict (0, 1) bounds at 6 decimal places; got {single_th}."
        )

    coefs_arr = [np.asarray(c) for c in nn_model.coefs_]
    if any(c.ndim != 2 for c in coefs_arr):
        raise ValueError(
            f"MLP weight matrices must be 2D; got {[c.shape for c in coefs_arr]}."
        )
    n_in, n_h1 = coefs_arr[0].shape
    h1_out, n_h2 = coefs_arr[1].shape
    h2_out, n_out = coefs_arr[2].shape
    if n_in != 16 or n_h1 <= 0 or n_h2 <= 0 or h1_out != n_h1 or h2_out != n_h2 or n_out != 1:
        raise ValueError(
            f"Incompatible MLP weight shapes for DrivePrintTinyML.h: "
            f"{[c.shape for c in coefs_arr]}."
        )
    expected_b_shapes = [(n_h1,), (n_h2,), (1,)]
    actual_b_shapes = [np.asarray(b).shape for b in nn_model.intercepts_]
    if actual_b_shapes != expected_b_shapes:
        raise ValueError(
            f"Incompatible MLP intercept shapes for DrivePrintTinyML.h: "
            f"expected {expected_b_shapes}, got {actual_b_shapes}."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        raw_mean = np.asarray(scaler.mean_, dtype=np.float32)
        raw_scale = np.asarray(scaler.scale_, dtype=np.float32)
    if raw_mean.shape != (n_in,) or raw_scale.shape != (n_in,):
        raise ValueError(
            f"Incompatible StandardScaler shapes for DrivePrintTinyML.h: "
            f"mean={raw_mean.shape}, scale={raw_scale.shape}, expected ({n_in},)."
        )
    if not np.all(np.isfinite(raw_mean)):
        raise ValueError("StandardScaler mean_ must contain finite float32-representable values.")
    if not np.all(np.isfinite(raw_scale)) or np.any(raw_scale < 0.0):
        raise ValueError("StandardScaler scale_ must contain finite non-negative values.")
    safe_scale = np.where(raw_scale == 0.0, 1.0, raw_scale).astype(np.float32)

    n_scaler = int(raw_mean.size + safe_scale.size)
    n_mlp = int(sum(np.asarray(a).size for a in (*coefs_arr, *nn_model.intercepts_)))
    n_total = n_scaler + n_mlp
    n_bytes = n_total * 4

    raw_driver = "" if auth_driver is None else str(auth_driver)
    clean_driver = re.sub(r'[\x00-\x1f\x7f\\"]', "", raw_driver).strip() or "Owner"
    content = "\n".join([
        "#pragma once",
        "// Auto-generated by firmware/train_esp32_model.py — do not edit manually.",
        f"// {n_total:,} float32 parameters ({n_scaler:,} StandardScaler + {n_mlp:,} MLP) = {n_bytes:,} bytes ({n_bytes / 1024.0:.2f} KiB).",
        "",
        "namespace DrivePrintWeights {",
        "",
        f'constexpr const char* AUTHORIZED_DRIVER = "{clean_driver}";',
        f"constexpr int INPUT_DIM  = {n_in};",
        f"constexpr int HIDDEN1_DIM = {n_h1};",
        f"constexpr int HIDDEN2_DIM = {n_h2};",
        f"constexpr float CALIBRATED_THRESHOLD = {locked_th_str}f;",
        f"constexpr float SINGLE_WINDOW_THRESHOLD = {single_th_str}f;",
        "",
        _fmt_cpp_array(scaler.mean_, "SCALER_MEAN"),
        "",
        _fmt_cpp_array(safe_scale, "SCALER_SCALE"),
        "",
        _fmt_cpp_array(nn_model.coefs_[0], "WEIGHTS_L1"),
        "",
        _fmt_cpp_array(nn_model.intercepts_[0], "BIASES_L1"),
        "",
        _fmt_cpp_array(nn_model.coefs_[1], "WEIGHTS_L2"),
        "",
        _fmt_cpp_array(nn_model.intercepts_[1], "BIASES_L2"),
        "",
        _fmt_cpp_array(nn_model.coefs_[2], "WEIGHTS_OUT"),
        "",
        _fmt_cpp_array(nn_model.intercepts_[2], "BIASES_OUT"),
        "",
        "} // namespace DrivePrintWeights",
        "",
    ])
    os.makedirs(os.path.dirname(os.path.abspath(header_path)), exist_ok=True)
    with open(header_path, "w", encoding="utf-8") as f:
        f.write(content)


def run_baseline_comparison(
    closed_df, open_df,
    X_tr, y_tr, g_tr, s_tr,
    X_cl, y_cl, g_cl, s_cl,
    X_op=None, y_op=None, g_op=None, s_op=None,
    precomputed_mlp=None,
):
    """
    Evaluates DrivePrint MLP (16->32->16->1) against 3 baseline models
    (Logistic Regression, Random Forest, One-Class SVM) under the exact same
    Purged 5-Fold CV -> Guard-Mode OOF calibration ((K-1)=7 warm-up mask,
    OOF Steady-State FAR <= 5.0%) -> Unified Two-Layer Track U protocol.
    """
    has_open = X_op is not None and y_op is not None and len(X_op) > 0 and len(np.unique(y_op)) >= 2
    specs = [
        ("MLP (16-32-16-1)", "mlp"),
        ("Logistic Regression", "logreg"),
        ("Random Forest", "rf"),
        ("One-Class SVM", "ocsvm"),
    ]
    results = []
    for label, kind in specs:
        if kind == "mlp" and precomputed_mlp is not None:
            results.append(precomputed_mlp)
            continue
        bundle = fit_model_bundle(X_tr, y_tr, model_kind=kind)
        p_oof, oof_blocks = compute_oof_probs(X_tr, y_tr, g_tr, s_tr, return_blocks=True, model_kind=kind)
        th, cal_info = calibrate_guard_threshold(
            y_tr,
            oof_blocks,
            s_tr,
            p_oof,
            max_far=DEFAULT_MAX_OOF_FAR,
            max_frr=DEFAULT_MAX_OOF_FRR,
            warn_on_fallback=True,
            return_info=True,
        )
        p_cl = score_model_bundle(bundle, X_cl)
        cl_res = evaluate_unified_two_layer(g_cl, s_cl, y_cl, p_cl, th)
        op_res = None
        if has_open:
            p_op = score_model_bundle(bundle, X_op)
            op_res = evaluate_unified_two_layer(g_op, s_op, y_op, p_op, th)
        h_stats, _, _, _ = evaluate_handoff_trials(
            closed_df, open_df if has_open else None, None, None, th, score_bundle=bundle
        )
        results.append({
            "label": label,
            "kind": kind,
            "tau": th,
            "cal_info": cal_info,
            "closed": cl_res,
            "open": op_res,
            "handoff": h_stats,
        })

    print("\nModel Comparison on Unseen Track U (Unified Two-Layer ESP32 Guard-Mode Protocol)")
    print("  Note: One-Class SVM (RBF, nu=0.05) is fitted strictly on Authorized (y=1) training windows.")
    print("-" * 134)
    print(
        f"{'Model':<20} | {'tau*':<5} | {'OOF FAR':<7} | {'OOF FRR':<7} | "
        f"{'Cl AUC':<6} | {'Cl EER':<6} | {'Cl Bal':<6} | {'Cl FAR':<6} | {'FRR':<5} | {'Ep':<3} | {'Cl TTA':<6} | "
        f"{'Op AUC':<6} | {'Op EER':<6} | {'Op Bal':<6} | {'Op FAR':<6} | {'Op TTA'}"
    )
    print("-" * 134)
    for r in results:
        cl = r["closed"]
        op = r["open"]
        ho = r["handoff"]
        cl_tta = (
            f"{ho['closed']['mean_s']:5.2f}s"
            if (ho and ho.get("closed") and ho["closed"]["mean_s"] is not None)
            else "  N/A "
        )
        if op is not None:
            op_auc = f"{op['auc']:6.3f}"
            op_eer = f"{op['eer']:5.1f}%"
            op_bal = f"{op['bal']:5.1f}%"
            op_far = f"{op['far']:5.1f}%"
            op_tta = (
                f"{ho['open']['mean_s']:5.2f}s"
                if (ho and ho.get("open") and ho["open"]["mean_s"] is not None)
                else "  N/A "
            )
        else:
            op_auc = op_eer = op_bal = op_far = op_tta = "  N/A "
        print(
            f"{r['label']:<20} | {r['tau']:<5.2f} | {r['cal_info']['oof_far']:>6.2f}% | {r['cal_info']['oof_frr']:>6.2f}% | "
            f"{cl['auc']:>6.3f} | {cl['eer']:>5.1f}% | {cl['bal']:>5.1f}% | {cl['far']:>5.1f}% | "
            f"{cl['frr']:>4.1f}% | {cl['episodes']:>3d} | {cl_tta:<6} | "
            f"{op_auc} | {op_eer} | {op_bal} | {op_far} | {op_tta}"
        )
    print("-" * 134)
    return results


# ============================================================================
# MAIN ENTRYPOINT
# ============================================================================

def main():
    """
    Runs the full training, Guard-Mode OOF calibration, unified two-layer Track U
    evaluation, 4-model baseline comparison, figure generation, and C++17 weight-export
    pipeline for ESP32-WROVER deployment.
    """
    # Ensure Windows redirected/piped cp1252 console streams never raise UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    firmware_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="DrivePrint ESP32 Training, Evaluation & Export Pipeline")
    parser.add_argument("--data-dir", default=os.path.join(firmware_dir, "Data"), help="Dataset directory (default: firmware/Data)")
    parser.add_argument("--out-dir", default=firmware_dir, help="Output directory for figures and .pkl bundle")
    parser.add_argument("--no-header-export", action="store_true", help="Skip overwriting firmware/include/DrivePrintModelWeights.h")
    args = parser.parse_args()

    try:
        train_df, closed_df, open_df = load_datasets(args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[!] Dataset not ready in '{args.data_dir}': {exc}")
        print("    Copy your recorded MicroSD '/Data' CSV files into:")
        print(f"      - {os.path.join(args.data_dir, 'Training Data')}")
        print(f"      - {os.path.join(args.data_dir, 'eval Data', 'Authorized_U_data')}")
        print(f"      - {os.path.join(args.data_dir, 'eval Data', 'Closed Set')}")
        print(f"      - {os.path.join(args.data_dir, 'eval Data', 'Open Set')} (optional)")
        sys.exit(1)

    # Print verified ESP32-WROVER firmware parity contract (verbatim from DrivePrintTinyML.h & Config.h)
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

    # Assertion (b): verify Guard-Mode state machine resets across block/session/idle boundaries
    verify_guard_boundary_resets()

    # Extract 16-D active windows with exact chronological stride indices
    X_tr, y_tr, g_tr, s_tr = extract_windows(train_df, return_strides=True)
    if len(X_tr) == 0 or len(np.unique(y_tr)) < 2:
        print("[!] Training Data must contain active windows from both authorized (1) and unauthorized (0) drivers.")
        sys.exit(1)

    X_cl, y_cl, g_cl, s_cl = extract_windows(closed_df, return_strides=True)
    if len(X_cl) == 0 or len(np.unique(y_cl)) < 2:
        print("[!] Closed-Set Track U evaluation requires active windows from both authorized (1) and unauthorized (0) drivers.")
        sys.exit(1)
    has_open = open_df is not None
    if has_open:
        X_op, y_op, g_op, s_op = extract_windows(open_df, return_strides=True)
        if len(X_op) == 0 or len(np.unique(y_op)) < 2:
            has_open = False
            open_df = None
            X_op = y_op = g_op = s_op = None
    else:
        X_op = y_op = g_op = s_op = None

    # Fit final StandardScaler and class-balanced MLP exclusively on Tracks A & B
    mlp_bundle = fit_model_bundle(X_tr, y_tr, model_kind="mlp")
    scaler = mlp_bundle["scaler"]
    nn_model = mlp_bundle["model"]

    # Calibrate and lock tau* strictly in Guard Mode on Purged 5-Fold OOF validation blocks
    # (masking the first K-1 = 7 active windows of each CV block; assertion (a) runs inside CV)
    p_oof, oof_blocks = compute_oof_probs(X_tr, y_tr, g_tr, s_tr, return_blocks=True, model_kind="mlp")
    verify_track_u_isolation(X_tr, g_tr, oof_blocks, scaler, g_cl, g_op)

    single_th = calibrate_threshold(y_tr, p_oof, max_far=DEFAULT_MAX_OOF_FAR, warn_on_fallback=False)
    locked_th, cal_info = calibrate_guard_threshold(
        y_tr,
        oof_blocks,
        s_tr,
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

    # Unified Two-Layer blind one-shot evaluation on Unseen Track U (NO warm-up masking!)
    p_cl = score_model_bundle(mlp_bundle, X_cl)
    cl_res = evaluate_unified_two_layer(g_cl, s_cl, y_cl, p_cl, locked_th)

    if has_open:
        p_op = score_model_bundle(mlp_bundle, X_op)
        op_res = evaluate_unified_two_layer(g_op, s_op, y_op, p_op, locked_th)
    else:
        p_op = op_res = None

    # Compute blind handoff latency & plot representative p(t) trace
    os.makedirs(args.out_dir, exist_ok=True)
    pt_path, handoff_stats = save_minimal_handoff_pt(closed_df, open_df, nn_model, scaler, locked_th, args.out_dir)

    auth_u_runs = len({str(g_cl[i]) for i in range(len(y_cl)) if int(y_cl[i]) == 1})
    cl_tta_str = (
        f"{handoff_stats['closed']['mean_s']:.2f} s"
        if (handoff_stats and handoff_stats.get("closed") and handoff_stats["closed"]["mean_s"] is not None)
        else "N/A"
    )
    op_tta_str = (
        f"{handoff_stats['open']['mean_s']:.2f} s"
        if (has_open and handoff_stats and handoff_stats.get("open") and handoff_stats["open"]["mean_s"] is not None)
        else "N/A"
    )

    # 1. Unified Two-Layer Evaluation Table on Unseen Track U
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

    print(f"\nUnified Two-Layer Evaluation on Unseen Track U (Frozen Guard-Mode tau* = {locked_th:.2f}, NO warm-up masking)")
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
    print(f"{'L2: Mean Time-to-Alert (Impostor Onset)':<40} | {cl_tta_str:<20} | {op_tta_str if has_open else 'N/A'}")
    print("-" * 84)

    # 2. Table I Cohort Active-Window Counts + Per-Driver Breakdown on Unseen Track U
    tr_auth_w = int(np.sum(y_tr == 1))
    tr_imp_w = int(np.sum(y_tr == 0))
    cl_auth_w = int(np.sum(y_cl == 1))
    cl_imp_w = int(np.sum(y_cl == 0))
    op_imp_w = int(np.sum(y_op == 0)) if has_open else 0
    tot_auth_w = tr_auth_w + cl_auth_w
    tot_cl_w = tr_imp_w + cl_imp_w
    tot_all_w = tot_auth_w + tot_cl_w + op_imp_w
    print("\nTable I Active-Window Counts (Tracks A+B+U)")
    print("-" * 74)
    print(f"Authorized Driver               : {tot_auth_w} active windows (Train: {tr_auth_w}, Track U: {cl_auth_w})")
    print(f"Closed-Set Impostors            : {tot_cl_w} active windows (Train: {tr_imp_w}, Track U: {cl_imp_w})")
    print(f"Open-Set Impostors              : {op_imp_w} active windows (Track U: {op_imp_w})")
    print(f"Total Cohort                    : {tot_all_w} active windows")
    print("-" * 74)

    print(f"\nPer-Driver Breakdown on Unseen Track U (Frozen Guard-Mode tau* = {locked_th:.2f})")
    print("-" * 96)
    print(f"{'Driver':<12} | {'Cohort':<20} | {'Runs':<4} | {'Act. Win':<8} | {'L2 Guard Err':<13} | {'L1 4-Win AUC':<12} | {'L1 4-Win EER'}")
    print("-" * 96)
    auth_sp = cl_res["sp"][y_cl == 1]
    seen_auth_drivers = set()
    eval_sets = [("Closed-Set", closed_df, g_cl, y_cl, cl_res["sp"], cl_res["preds"])]
    if has_open:
        eval_sets.append(("Open-Set", open_df, g_op, y_op, op_res["sp"], op_res["preds"]))
    for set_lbl, df_e, g_e, y_e, sp_e, pr_e in eval_sets:
        fmap = {fid: str(sub["driver_name"].iloc[0]) for fid, sub in df_e.groupby("_file_id", sort=False)}
        g_s = np.array([g[0] if isinstance(g, tuple) else str(g) for g in g_e])
        drvs = np.array([fmap[g] for g in g_s])
        for d, auth_flag in sorted(set(zip(drvs, y_e)), key=lambda pair: (-int(pair[1]), pair[0])):
            m = (drvs == d) & (y_e == auth_flag)
            n_runs = len(set(g_s[m]))
            n_win = int(np.sum(m))
            if int(auth_flag) == 1:
                if set_lbl != "Closed-Set" or d in seen_auth_drivers:
                    continue
                seen_auth_drivers.add(d)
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

    # 3. Baseline Model Comparison (MLP vs. Logistic Regression, Random Forest, One-Class SVM)
    run_baseline_comparison(
        closed_df, open_df,
        X_tr, y_tr, g_tr, s_tr,
        X_cl, y_cl, g_cl, s_cl,
        X_op, y_op, g_op, s_op,
        precomputed_mlp={
            "label": "MLP (16-32-16-1)",
            "kind": "mlp",
            "tau": locked_th,
            "cal_info": cal_info,
            "closed": cl_res,
            "open": op_res,
            "handoff": handoff_stats,
        },
    )

    # 4. Generate Remaining Minimalist Figures + Ablation & Feature Importance Tables
    roc_path = save_minimal_roc(
        y_cl, cl_res["sp"], cl_res,
        y_op, op_res["sp"] if has_open else None, op_res,
        args.out_dir,
    )
    abl_path = run_ablation_study(
        train_df, closed_df, open_df,
        X_tr, y_tr, g_tr, s_tr,
        X_cl, y_cl, g_cl, s_cl,
        X_op, y_op, g_op, s_op,
        p_cl, p_op, single_th,
        cl_res, op_res, args.out_dir,
    )
    fi_path = run_feature_importance(nn_model, scaler, closed_df, open_df, args.out_dir)

    if handoff_stats is not None:
        pre_n = handoff_stats.get("pre_alarmed", 0)
        pre_txt = f"; {pre_n} pre-alarmed excluded" if pre_n > 0 else ""
        if handoff_stats["median_s"] is not None:
            clr_txt = f" | Recovery Clear Median = {handoff_stats['clear_median_s']:.2f} s" if handoff_stats.get("clear_median_s") is not None else ""
            print(
                f"\nUnbiased Mid-Drive Handoff Alert Time (Table III): "
                f"Median = {handoff_stats['median_s']:.2f} s | Mean = {handoff_stats['mean_s']:.2f} s{clr_txt} "
                f"({handoff_stats['detected']}/{handoff_stats['total']} blind takeovers detected{pre_txt})"
            )
        else:
            print(f"\nUnbiased Mid-Drive Handoff Alert Time: 0/{handoff_stats['total']} takeovers detected{pre_txt}")

        # Split Closed-Set and Open-Set Mean Time-to-Alert for Table IV
        for label, key in [("Closed-Set", "closed"), ("Open-Set", "open")]:
            cs = handoff_stats.get(key)
            if cs is None:
                continue
            c_pre = cs.get("pre_alarmed", 0)
            c_pre_txt = f"; {c_pre} pre-alarmed excluded" if c_pre > 0 else ""
            if cs["mean_s"] is not None:
                print(
                    f"  - Table IV Mean Time-to-Alert ({label:<10}) : "
                    f"Mean = {cs['mean_s']:.2f} s | Median = {cs['median_s']:.2f} s "
                    f"({cs['detected']}/{cs['total']} detected{c_pre_txt})"
                )
            else:
                print(
                    f"  - Table IV Mean Time-to-Alert ({label:<10}) : "
                    f"N/A (0/{cs['total']} detected{c_pre_txt})"
                )

    # 5. Serialize Bundle & Export C++17 Header for ESP32 Flash
    auth_drivers = train_df[train_df["is_authorized"] == 1]["driver_name"].unique()
    auth_name = str(auth_drivers[0]) if len(auth_drivers) > 0 else "Owner"
    pkl_path = os.path.join(args.out_dir, "driveprint_esp32_model.pkl")
    joblib.dump(
        {
            "nn_model": nn_model,
            "scaler": scaler,
            "threshold_nn": float(locked_th),
            "single_th_nn": float(single_th),
            "window_size": WINDOW_SIZE,
            "stride_size": STRIDE_SIZE,
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "authorized_driver": auth_name,
        },
        pkl_path,
    )

    if not args.no_header_export:
        header_path = os.path.join(firmware_dir, "include", "DrivePrintModelWeights.h")
        export_esp32_header(nn_model, scaler, locked_th, single_th, auth_name, header_path)
        print(f"Exported C++ weights -> {header_path}")

    print(f"Saved figures -> {roc_path}, {pt_path}, {abl_path}, {fi_path}")


if __name__ == "__main__":
    main()
