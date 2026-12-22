"""
DrivePrint — Real-Time Biometric Driver Authentication Guard (sim/live_guard.py)

Performs continuous driver authentication every 0.5 seconds (2.0-second sliding window @ 20 Hz)
using the trained Compact Neural Network (MLP) and StandardScaler bundle.
Supports two live operating modes:
  1. 'forza' : Real-time UDP telemetry listener for Forza Horizon / Forza Motorsport (port 5000)
               with a floating always-on-top HUD overlay and audible unauthorized alarm.
  2. 'demo'  : Real-time playback of an unseen Track U handover from the Authorized driver
               to an Unauthorized impostor, demonstrating 4.0-second takeover detection.
"""

import os
import sys
import time
import errno
import socket
import struct
import threading
import argparse
import importlib.util
from collections import deque
import joblib
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

try:
    from colorama import init as colorama_init, Fore, Back, Style
    colorama_init(autoreset=True)
except ImportError:
    class _DummyColor:
        """No-op ANSI color fallback when `colorama` is not installed."""
        def __getattr__(self, _):
            """Returns an empty ANSI code string for any requested color attribute."""
            return ""
    Fore = Back = Style = _DummyColor()

# Sampling & sliding-window constants (must match sim/train_model.py and ESP32 DrivePrintTinyML.h)
SAMPLING_RATE_HZ = 20
DT = 1.0 / SAMPLING_RATE_HZ                             # 0.05 s (50 ms)
WINDOW_SECONDS = 2.0
STRIDE_SECONDS = 0.5
WINDOW_SIZE = int(WINDOW_SECONDS * SAMPLING_RATE_HZ)    # 40 samples (2.0 seconds)
STRIDE_SIZE = int(STRIDE_SECONDS * SAMPLING_RATE_HZ)    # 10 samples (0.5 seconds)
ALARM_CONSECUTIVE_WINDOWS = 8                           # 8 consecutive strides (4.0 s) to confirm impostor
MAX_UDP_DRAIN_PACKETS = 256                             # Cap per-tick UDP drain loop against flood livelock

# Supported Forza "Data Out" Dash packet lengths:
#   - 311 B: Forza Motorsport 7 Dash
#   - 323 B: Forza Horizon 4 Dash
#   - 324 B: Forza Horizon 5 Dash
#   - 331 B: Forza Motorsport (2023) Dash (311 B layout + 20 B trailing tire wear / track ordinal)
VALID_FORZA_SIZES = (311, 323, 324, 331)

_TRANSIENT_UDP_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "ECONNRESET", None),
        getattr(errno, "EMSGSIZE", None),
        getattr(errno, "WSAECONNRESET", None),
        getattr(errno, "WSAEMSGSIZE", None),
    )
    if code is not None
)
_TRANSIENT_UDP_WINERRORS = frozenset((10040, 10054))  # WSAEMSGSIZE, WSAECONNRESET


_BEEP_LOCK = threading.Lock()
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _is_finite_float32(val: float) -> bool:
    """Returns True if `val` is finite and representable in IEEE 754 float32 without overflow."""
    return bool(np.isfinite(val) and abs(val) <= _FLOAT32_MAX)


def _is_transient_udp_error(exc: OSError) -> bool:
    """Returns True for transient UDP socket errors (WSAECONNRESET / WSAEMSGSIZE)."""
    if isinstance(exc, ConnectionResetError):
        return True
    if getattr(exc, "winerror", None) in _TRANSIENT_UDP_WINERRORS:
        return True
    return exc.errno in _TRANSIENT_UDP_ERRNOS


def extract_single_window_features(win_array: np.ndarray) -> np.ndarray:
    """
    Extracts the 16 track-invariant behavioral control features from a single
    (40, 5) window of [throttle, brake, steering, d_throttle, d_steering].
    Feature order is 100% identical to sim/train_model.py and firmware/include/DrivePrintTinyML.h.
    """
    win64 = np.asarray(win_array, dtype=np.float64)
    th = win64[:, 0]
    br = win64[:, 1]
    st = win64[:, 2]
    d_th = win64[:, 3]
    d_st = win64[:, 4]

    feat_vec = [
        np.mean(np.abs(d_st)),                                                      # 1. Mean absolute steering correction rate
        np.std(d_st),                                                               # 2. Standard deviation of steering rate
        np.max(np.abs(d_st)),                                                       # 3. Peak steering correction rate in window
        np.sum(((d_st[:-1] > 0) & (d_st[1:] < 0)) | ((d_st[:-1] < 0) & (d_st[1:] > 0))),  # 4. Steering direction reversal count
        np.mean(np.abs(st)),                                                        # 5. Mean absolute steering magnitude
        np.std(st),                                                                 # 6. Steering angle standard deviation
        np.mean(th),                                                                # 7. Mean throttle position
        np.std(th),                                                                 # 8. Throttle modulation standard deviation
        np.mean(np.abs(d_th)),                                                      # 9. Mean absolute throttle transition rate
        np.std(d_th),                                                               # 10. Standard deviation of throttle rate
        np.mean(br),                                                                # 11. Mean brake pressure
        np.std(br),                                                                 # 12. Brake modulation standard deviation
        float(np.mean(th > 0.85)),                                                  # 13. Full-throttle engagement ratio
        float(np.mean((th < 0.05) & (br < 0.05))),                                  # 14. Zero-pedal coasting ratio
        float(np.mean(br > 0.10)),                                                  # 15. Active braking engagement ratio
        float(np.percentile(np.abs(d_st), 90)),                                     # 16. 90th-percentile steering rate sharpness
    ]
    return np.array([feat_vec], dtype=np.float32)


def load_or_train_model(model_path=None):
    """
    Loads the serialized Neural Network + StandardScaler bundle from `model_path`
    (or the canonical `sim/driveprint_live_model.pkl` beside this script, never
    from an arbitrary CWD). If the default bundle is absent, invokes train_model.main().
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if model_path is not None:
        resolved = os.path.abspath(model_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Model bundle not found at '{resolved}'.")
        print(f"[*] Loading trained model bundle from: {resolved}")
        return joblib.load(resolved)

    canonical_path = os.path.join(script_dir, "driveprint_live_model.pkl")
    if os.path.isfile(canonical_path):
        print(f"[*] Loading trained model bundle from: {canonical_path}")
        return joblib.load(canonical_path)

    print("[!] Model bundle 'driveprint_live_model.pkl' not found. Training now via train_model.py...")
    train_script_path = os.path.join(script_dir, "train_model.py")
    if not os.path.isfile(train_script_path):
        raise FileNotFoundError(f"Canonical training script not found at '{train_script_path}'.")
    spec = importlib.util.spec_from_file_location("_driveprint_canonical_train_model", train_script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load training script spec from '{train_script_path}'.")
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)
    train_mod.main()

    if os.path.isfile(canonical_path):
        return joblib.load(canonical_path)

    raise FileNotFoundError(f"Could not find or generate '{canonical_path}'.")


def parse_forza_udp_packet(data: bytes):
    """
    Parses a raw Forza "Data Out" UDP packet using control inputs only (no speed or GPS):
      1. Forza Horizon 4/5 Dash format (323 or 324 bytes, includes 12-byte Horizon car block):
         - Throttle : uint8 @ byte 315 (0..255)
         - Brake    : uint8 @ byte 316 (0..255)
         - Steering : int8  @ byte 320 (-127..127)
      2. Forza Motorsport 7 / Motorsport (2023) Dash format (311 or 331 bytes):
         - Throttle : uint8 @ byte 303
         - Brake    : uint8 @ byte 304
         - Steering : int8  @ byte 308
    Rejects all other packet sizes (e.g., 232-byte Sled packets or non-Forza datagrams).
    """
    n = len(data)
    if n not in VALID_FORZA_SIZES:
        return False, 0.0, 0.0, 0.0

    is_race_on = struct.unpack_from("<i", data, 0)[0] == 1

    # When the game is paused or in menus, zero all telemetry so the guard enters IDLE cleanly
    if not is_race_on:
        return False, 0.0, 0.0, 0.0

    if n in (323, 324):
        # Forza Horizon 4/5 Dash packet (323 or 324 bytes)
        raw_accel = data[315]
        raw_brake = data[316]
        raw_steer = struct.unpack_from("<b", data, 320)[0]
    else:
        # Forza Motorsport 7 / Motorsport (2023) Dash packet (311 or 331 bytes)
        raw_accel = data[303]
        raw_brake = data[304]
        raw_steer = struct.unpack_from("<b", data, 308)[0]

    throttle = round(float(np.clip(raw_accel / 255.0, 0.0, 1.0)), 4)
    brake = round(float(np.clip(raw_brake / 255.0, 0.0, 1.0)), 4)
    steering = round(float(np.clip(raw_steer / 127.0, -1.0, 1.0)), 4)

    return True, throttle, brake, steering


def trigger_alarm_beep(async_beep=True):
    """
    Emits a short non-blocking audible alert on Windows once per alarm cycle (every 8 strides)
    when an unauthorized driver is confirmed, dropping overlapping requests while a tone plays.
    """
    if not HAS_WINSOUND:
        return
    if not _BEEP_LOCK.acquire(blocking=False):
        return

    def _beep():
        """Plays a 950 Hz 200 ms tone via Windows `winsound`."""
        try:
            winsound.Beep(950, 200)
        except Exception:
            pass
        finally:
            _BEEP_LOCK.release()

    if async_beep:
        try:
            threading.Thread(target=_beep, daemon=True).start()
        except Exception:
            _BEEP_LOCK.release()
    else:
        _beep()


class LiveHUDWindow:
    """
    Always-on-top Tkinter overlay HUD displayed above the simulation window.
    Shows current authentication state (IDLE, AUTHORIZED in green, or flashing UNAUTHORIZED in red)
    along with live buzzer status. Falls back gracefully to terminal-only mode if Tkinter is unavailable.
    """
    def __init__(self, auth_driver_name="Owner", threshold=0.50):
        """Creates the always-on-top Tkinter HUD window or disables GUI cleanly if unavailable."""
        self.auth_driver_name = auth_driver_name
        self.threshold = threshold
        self.enabled = False
        self.flash_toggle = False
        self.root = None
        try:
            import tkinter as tk
            self.tk = tk
            self.root = tk.Tk()
            self.root.title(f"DrivePrint Biometric Guard — Owner: {auth_driver_name}")
            self.root.geometry("440x175+30+30")
            self.root.attributes("-topmost", True)
            self.root.configure(bg="#2b2d42")
            self.root.protocol("WM_DELETE_WINDOW", self._on_close)

            self.title_lbl = tk.Label(
                self.root,
                text="DRIVEPRINT LIVE BIOMETRIC GUARD  [IDLE]",
                font=("Segoe UI", 11, "bold"),
                fg="#d8f3dc",
                bg="#2b2d42",
            )
            self.title_lbl.pack(pady=(14, 6))

            self.status_lbl = tk.Label(
                self.root,
                text="⏸ IDLE",
                font=("Segoe UI", 24, "bold"),
                fg="white",
                bg="#2b2d42",
            )
            self.status_lbl.pack(pady=6)

            self.buzzer_lbl = tk.Label(
                self.root,
                text="🔇 BUZZER: OFF",
                font=("Segoe UI", 15, "bold"),
                fg="#adb5bd",
                bg="#2b2d42",
            )
            self.buzzer_lbl.pack(pady=6)

            self.enabled = True
        except Exception as exc:
            if self.root is not None:
                try:
                    self.root.destroy()
                except Exception:
                    pass
                self.root = None
            print(f"[!] GUI Overlay disabled ({exc}). Running in Terminal HUD mode.")
            self.enabled = False

    def close(self):
        """Destroys the Tkinter HUD window cleanly if it is still open."""
        self.enabled = False
        if self.root is not None:
            try:
                self.root.destroy()
            except Exception:
                pass
            self.root = None

    def _on_close(self):
        """Handles user closing the overlay window while keeping terminal monitoring active."""
        self.close()

    def pump_events(self):
        """Processes pending Tkinter UI events without altering the displayed guard state."""
        if not self.enabled:
            return
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.enabled = False

    def update_view(self, state: str):
        """Refreshes the HUD colors, status banner, and buzzer indicator for the current state."""
        if not self.enabled:
            return
        try:
            if state == "IDLE":
                bg_color = "#2b2d42"
                top_text = "DRIVEPRINT LIVE BIOMETRIC GUARD  [IDLE]"
                status_text = "⏸ IDLE"
                buzzer_text = "🔇 BUZZER: OFF"
                buzzer_fg = "#adb5bd"
            elif state == "ALARM":
                self.flash_toggle = not self.flash_toggle
                bg_color = "#d90429" if self.flash_toggle else "#6a040f"
                top_text = "DRIVEPRINT LIVE BIOMETRIC GUARD"
                status_text = "🚨 UNAUTHORIZED 🚨"
                buzzer_text = "🔊 BUZZER: ON (BUZZING)"
                buzzer_fg = "#ffffff"
            else:
                bg_color = "#1b4332"
                top_text = "DRIVEPRINT LIVE BIOMETRIC GUARD"
                status_text = "✔ AUTHORIZED"
                buzzer_text = "🔇 BUZZER: OFF"
                buzzer_fg = "#b7e4c7"

            self.root.configure(bg=bg_color)
            self.title_lbl.configure(bg=bg_color, text=top_text)
            self.status_lbl.configure(bg=bg_color, text=status_text)
            self.buzzer_lbl.configure(bg=bg_color, text=buzzer_text, fg=buzzer_fg)

            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.enabled = False


class DrivePrintLiveEngine:
    """
    Stateful real-time biometric decision engine:
      - Maintains a 40-sample (2.0s) circular sliding buffer at 20 Hz
      - Evaluates driver identity every 10 samples (0.5s stride)
      - Smooths posterior probabilities across recent windows
      - Requires 8 consecutive unauthorized evaluations (4.0s) with unlock hysteresis
        before triggering the alarm
    """
    def __init__(self, bundle, use_gui=True, custom_threshold=None, enable_sound=True):
        """Initializes the MLP classifier, StandardScaler, sliding buffers, and optional HUD."""
        if not isinstance(bundle, dict) or "nn_model" not in bundle or "scaler" not in bundle:
            raise ValueError("Model bundle must be a dict containing 'nn_model' and 'scaler'.")
        self.nn_model = bundle["nn_model"]
        self.active_model = self.nn_model
        self.scaler = bundle["scaler"]
        if not callable(getattr(self.active_model, "predict_proba", None)) or not callable(getattr(self.scaler, "transform", None)):
            raise ValueError(
                "Model bundle must provide a model with callable 'predict_proba' and a scaler with callable 'transform'."
            )
        self.auth_driver = bundle.get("authorized_driver", "Owner")
        self.enable_sound = bool(enable_sound)

        raw_classes = getattr(self.active_model, "classes_", None)
        if raw_classes is None:
            raise ValueError("Trained model is missing 'classes_' attribute.")
        try:
            classes = list(raw_classes)
        except TypeError as exc:
            raise ValueError(f"Trained model 'classes_' must be iterable; got {raw_classes!r}.") from exc
        if 1 not in classes:
            raise ValueError(f"Trained model does not contain authorized class label 1; got {classes}.")
        self._class1_idx = classes.index(1)

        # Load calibrated threshold from training bundle unless overridden via CLI
        if custom_threshold is not None:
            if isinstance(custom_threshold, (bool, np.bool_)):
                raise ValueError(f"Custom threshold must lie strictly inside (0, 1); got {custom_threshold!r}.")
            try:
                th_val = float(custom_threshold)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Custom threshold must lie strictly inside (0, 1); got {custom_threshold!r}.") from exc
            if not (np.isfinite(th_val) and 0.0 < th_val < 1.0):
                raise ValueError(f"Custom threshold must lie strictly inside (0, 1); got {custom_threshold!r}.")
            self.threshold = th_val
        else:
            raw_default_th = bundle.get("threshold_nn", 0.50)
            if isinstance(raw_default_th, (bool, np.bool_)) or raw_default_th is None:
                raise ValueError(f"Bundle threshold_nn must lie strictly inside (0, 1); got {raw_default_th!r}.")
            try:
                default_th = float(raw_default_th)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Bundle threshold_nn must lie strictly inside (0, 1); got {raw_default_th!r}.") from exc
            if not (np.isfinite(default_th) and 0.0 < default_th < 1.0):
                raise ValueError(f"Bundle threshold_nn must lie strictly inside (0, 1); got {raw_default_th!r}.")
            self.threshold = default_th

        self.buffer = deque(maxlen=WINDOW_SIZE)
        self.prob_history = deque(maxlen=4)
        self.samples_since_eval = 0
        self.unauth_counter = 0
        self.in_alarm = False
        self._alarm_ticks = 0

        self.prev_th = 0.0
        self.prev_st = 0.0
        self.has_prev = False

        self.hud = LiveHUDWindow(auth_driver_name=self.auth_driver, threshold=self.threshold) if use_gui else None

    def close(self):
        """Releases any open GUI overlay resources owned by this engine."""
        if self.hud is not None:
            self.hud.close()

    def push_sample(
        self,
        throttle: float,
        brake: float,
        steering: float,
        d_th=None,
        d_st=None,
    ):
        """
        Ingests one 20 Hz control-only telemetry sample, updates control derivatives and the
        circular buffer, and runs Neural Network inference every STRIDE_SIZE (10) samples.
        Matches firmware/include/DrivePrintTinyML.h 1-to-1 (zero speed or GPS sensors).
        """
        # Reject non-finite telemetry without mutating state (matches DrivePrintTinyML.h)
        try:
            throttle = float(throttle)
            brake = float(brake)
            steering = float(steering)
            d_th_val = None if d_th is None else float(d_th)
            d_st_val = None if d_st is None else float(d_st)
        except (TypeError, ValueError, OverflowError):
            return None

        if not (
            _is_finite_float32(throttle)
            and _is_finite_float32(brake)
            and _is_finite_float32(steering)
        ):
            return None
        if (d_th_val is not None and not _is_finite_float32(d_th_val)) or (
            d_st_val is not None and not _is_finite_float32(d_st_val)
        ):
            return None

        if not self.has_prev:
            d_throttle = 0.0 if d_th_val is None else d_th_val
            d_steering = 0.0 if d_st_val is None else d_st_val
        else:
            d_throttle = (throttle - self.prev_th) / DT if d_th_val is None else d_th_val
            d_steering = (steering - self.prev_st) / DT if d_st_val is None else d_st_val

        if not (_is_finite_float32(d_throttle) and _is_finite_float32(d_steering)):
            return None

        self.has_prev = True
        self.prev_th = throttle
        self.prev_st = steering

        # Append normalized sample to 40-sample (2.0s) circular window
        self.buffer.append([throttle, brake, steering, d_throttle, d_steering])
        self.samples_since_eval += 1

        # Wait until the initial 2.0-second window is populated
        if len(self.buffer) < WINDOW_SIZE:
            if self.hud:
                self.hud.update_view("IDLE")
            return None

        # Evaluate biometric signature every 0.5 seconds (10 samples)
        if self.samples_since_eval >= STRIDE_SIZE:
            self.samples_since_eval = 0
            win_arr = np.array(self.buffer, dtype=np.float32)

            # Control-only IDLE check matching firmware/include/DrivePrintTinyML.h
            is_idle_controls = (
                (np.max(win_arr[:, 0]) < 0.02)
                and (np.max(win_arr[:, 1]) < 0.02)
                and (np.max(np.abs(win_arr[:, 2])) < 0.03)
                and (np.max(np.abs(win_arr[:, 4])) < 0.05)
            )
            if is_idle_controls:
                # Clear 4-window smoother across stops while FREEZING anomaly counter & alarm latch
                # so brief parked pauses cannot reset an impostor's accumulated state (matches DrivePrintTinyML.h)
                self.prob_history.clear()
                self._alarm_ticks = 0
                state = "IDLE"
                self.print_terminal_status(state)
                if self.hud:
                    self.hud.update_view(state)
                return state, 0.5, self.unauth_counter

            feats = extract_single_window_features(win_arr)
            if not np.all(np.isfinite(feats)):
                if self.hud:
                    self.hud.pump_events()
                return None
            with np.errstate(over="ignore", invalid="ignore"):
                feats_scaled = self.scaler.transform(feats)
            if not np.all(np.isfinite(feats_scaled)):
                if self.hud:
                    self.hud.pump_events()
                return None

            # Compute posterior probability of the Authorized owner (class 1)
            raw_prob = float(self.active_model.predict_proba(feats_scaled)[0, self._class1_idx])
            if not np.isfinite(raw_prob):
                if self.hud:
                    self.hud.pump_events()
                return None

            self.prob_history.append(raw_prob)
            smooth_prob = float(np.mean(self.prob_history))

            # Symmetric decaying anomaly counter [0, K] with clamped unlock hysteresis (+0.10, max 0.95)
            unlock_th = (
                max(self.threshold, min(self.threshold + 0.10, 0.95))
                if self.in_alarm
                else self.threshold
            )
            if smooth_prob < unlock_th:
                if self.unauth_counter < ALARM_CONSECUTIVE_WINDOWS:
                    self.unauth_counter += 1
                if self.unauth_counter >= ALARM_CONSECUTIVE_WINDOWS:
                    self.in_alarm = True
            else:
                if self.unauth_counter > 0:
                    self.unauth_counter -= 1
                if self.in_alarm and self.unauth_counter == 0:
                    self.in_alarm = False

            state = "ALARM" if self.in_alarm else "AUTHORIZED"
            if self.in_alarm:
                self._alarm_ticks += 1
            else:
                self._alarm_ticks = 0

            self.print_terminal_status(state)
            if self.hud:
                self.hud.update_view(state)

            # Trigger audible alert immediately at alarm onset and every 8 active alarm strides (4.0 s)
            if self.enable_sound and state == "ALARM" and ((self._alarm_ticks - 1) % ALARM_CONSECUTIVE_WINDOWS == 0):
                trigger_alarm_beep(async_beep=True)

            return state, smooth_prob, self.unauth_counter

        if self.hud:
            self.hud.pump_events()
        return None

    def reset_idle(self):
        """Clears sliding buffers, derivative history, and alarm state on UDP stream loss."""
        self.buffer.clear()
        self.prob_history.clear()
        self.samples_since_eval = 0
        self.unauth_counter = 0
        self.in_alarm = False
        self._alarm_ticks = 0
        self.prev_th = 0.0
        self.prev_st = 0.0
        self.has_prev = False
        if self.hud:
            self.hud.update_view("IDLE")

    def print_terminal_status(self, state: str):
        """Prints a single color-coded authorization and buzzer status line to stdout."""
        if state == "IDLE":
            color = Fore.CYAN + Style.BRIGHT
            msg = f"{color} ⏸ IDLE          |  🔇 BUZZER: OFF {Style.RESET_ALL}"
            ascii_msg = f"{color} [IDLE]          |  BUZZER: OFF {Style.RESET_ALL}"
        elif state == "ALARM":
            color = Back.RED + Fore.WHITE + Style.BRIGHT
            msg = f"{color} 🚨 UNAUTHORIZED  |  🔊 BUZZER: ON (BUZZING) 🚨 {Style.RESET_ALL}"
            ascii_msg = f"{color} [!] UNAUTHORIZED |  BUZZER: ON (BUZZING) [!] {Style.RESET_ALL}"
        else:
            color = Fore.GREEN + Style.BRIGHT
            msg = f"{color} 🟢 AUTHORIZED    |  🔇 BUZZER: OFF {Style.RESET_ALL}"
            ascii_msg = f"{color} [OK] AUTHORIZED  |  BUZZER: OFF {Style.RESET_ALL}"
        try:
            print(msg)
        except UnicodeEncodeError:
            print(ascii_msg)


def run_live_forza_udp(engine: DrivePrintLiveEngine, ip: str, port: int):
    """
    Listens in real time to Forza "Data Out" UDP packets (default 127.0.0.1:5000),
    drains queued OS datagrams to eliminate latency, and feeds phase-locked 20 Hz
    samples into DrivePrintLiveEngine.
    """
    if isinstance(port, (bool, np.bool_)) or not isinstance(port, (int, np.integer)) or not (1 <= int(port) <= 65535):
        raise ValueError(f"UDP port must be an integer between 1 and 65535; got {port!r}.")
    port = int(port)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((ip, port))
    except OSError as exc:
        sock.close()
        raise OSError(
            f"Could not bind UDP socket on {ip}:{port} ({exc}). "
            "Ensure no other logger or guard instance is bound to this port."
        ) from exc
    except Exception:
        sock.close()
        raise
    udp_idle_timeout_sec = 1.5
    hud_pump_interval_sec = 0.05
    time_eps = 1e-6
    sock.settimeout(hud_pump_interval_sec)

    print("=" * 92)
    print(f"=== DrivePrint Live Forza UDP Guard Listening on {ip}:{port} (Sampling @ 20 Hz) ===")
    print(f"=== Make sure Forza 'Data Out' is ON -> IP: {ip}, Port: {port:<18} ===")
    print("=" * 92)

    next_sample_time = time.perf_counter()
    last_valid_pkt_time = next_sample_time
    last_hud_pump_time = next_sample_time
    last_sample_time = None
    connected_announced = False
    paused_idle = False

    def _handle_idle_or_pump(now_ts: float, idle_elapsed: bool, force_pump: bool = False):
        nonlocal paused_idle, last_hud_pump_time, last_sample_time
        if idle_elapsed:
            if not paused_idle:
                engine.reset_idle()
                engine.print_terminal_status("IDLE")
                paused_idle = True
                last_sample_time = None
                last_hud_pump_time = now_ts
            elif engine.hud and (force_pump or (now_ts - last_hud_pump_time) >= hud_pump_interval_sec - time_eps):
                engine.hud.pump_events()
                last_hud_pump_time = now_ts
        elif engine.hud and (force_pump or (now_ts - last_hud_pump_time) >= hud_pump_interval_sec - time_eps):
            engine.hud.pump_events()
            last_hud_pump_time = now_ts

    try:
        while True:
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                now = time.perf_counter()
                # After 1.5 s without valid packets, clear stale guard buffers cleanly while pumping HUD @ 20 Hz
                _handle_idle_or_pump(
                    now,
                    idle_elapsed=((now - last_valid_pkt_time) >= udp_idle_timeout_sec - time_eps),
                    force_pump=True,
                )
                continue
            except OSError as exc:
                if _is_transient_udp_error(exc):
                    now = time.perf_counter()
                    _handle_idle_or_pump(
                        now,
                        idle_elapsed=((now - last_valid_pkt_time) >= udp_idle_timeout_sec - time_eps),
                    )
                    time.sleep(0.005)
                    continue
                raise

            now = time.perf_counter()
            if len(data) not in VALID_FORZA_SIZES:
                _handle_idle_or_pump(
                    now,
                    idle_elapsed=((now - last_valid_pkt_time) >= udp_idle_timeout_sec - time_eps),
                )
                continue

            # Reset stale buffers if >= 1.5 s elapsed since the previous valid packet (e.g., HUD drag stall)
            pkt_gap = now - last_valid_pkt_time
            if pkt_gap >= udp_idle_timeout_sec - time_eps:
                _handle_idle_or_pump(now, idle_elapsed=True)
            elif pkt_gap >= 3 * DT - time_eps:
                engine.has_prev = False
            last_valid_pkt_time = now

            # Drain socket buffer (bounded against flood livelock), retaining only the freshest valid frame
            latest_data = data
            sock.setblocking(False)
            try:
                for _ in range(MAX_UDP_DRAIN_PACKETS):
                    try:
                        pkt, _ = sock.recvfrom(4096)
                        if len(pkt) in VALID_FORZA_SIZES:
                            latest_data = pkt
                    except BlockingIOError:
                        break
                    except OSError as exc:
                        if _is_transient_udp_error(exc):
                            break
                        raise
            finally:
                sock.settimeout(hud_pump_interval_sec)

            if not connected_announced:
                connected_announced = True
                print(
                    f"{Fore.GREEN}[*] CONNECTED! Receiving Forza UDP telemetry packets "
                    f"(size: {len(latest_data)} bytes).{Style.RESET_ALL}"
                )

            now = time.perf_counter()
            is_race_on, th, br, st = parse_forza_udp_packet(latest_data)
            if not is_race_on:
                # Reset cleanly on game pause immediately (even if arriving before next 20 Hz tick)
                # and throttle HUD pumping across 60 Hz menu packet streams.
                _handle_idle_or_pump(now, idle_elapsed=True)
                continue

            if now + time_eps < next_sample_time:
                continue

            # Maintain drift-free 20 Hz sampling cadence without back-to-back double-ticks
            next_sample_time += DT
            if next_sample_time <= now + time_eps:
                next_sample_time = now + DT

            # Clear derivative history across any >= 150 ms gap between pushed 20 Hz samples
            if last_sample_time is not None and (now - last_sample_time) >= 3 * DT - time_eps:
                engine.has_prev = False
            paused_idle = False
            last_sample_time = now
            last_hud_pump_time = now
            engine.push_sample(th, br, st)

    except KeyboardInterrupt:
        print("\n[*] Stopping Live Forza Guard.")
    finally:
        sock.close()


def _prepare_demo_dataframe(csv_path: str) -> pd.DataFrame:
    """
    Loads a recorded CSV session for demo playback, ensuring clean numeric values
    and computing first-order derivatives if absent.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    req_cols = ["throttle", "brake", "steering"]
    missing_cols = [c for c in req_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Demo CSV '{csv_path}' is missing required columns: {missing_cols}")

    for col in req_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "timestamp_s" in df.columns:
        df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        df = (
            df.dropna(subset=req_cols + ["timestamp_s"])
            .sort_values("timestamp_s", kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        df = df.dropna(subset=req_cols).reset_index(drop=True)

    if "d_throttle" not in df.columns:
        df["d_throttle"] = (
            (df["throttle"].diff() * SAMPLING_RATE_HZ)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
    else:
        df["d_throttle"] = (
            pd.to_numeric(df["d_throttle"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

    if "d_steering" not in df.columns:
        df["d_steering"] = (
            (df["steering"].diff() * SAMPLING_RATE_HZ)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
    else:
        df["d_steering"] = (
            pd.to_numeric(df["d_steering"], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

    return df


def _is_idle_segment(arr: np.ndarray) -> bool:
    """Returns True if all control channels across `arr` remain below idle thresholds."""
    return bool(
        np.max(arr[:, 0]) < 0.02
        and np.max(arr[:, 1]) < 0.02
        and np.max(np.abs(arr[:, 2])) < 0.03
        and np.max(np.abs(arr[:, 4])) < 0.05
    )


def _select_first_active_slice(df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """
    Selects the first contiguous active driving segment of length `n_samples`
    using control-only idle filtering (strictly model-free, zero cherry-picking).
    """
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)) or int(n_samples) <= 0:
        raise ValueError(f"n_samples must be a positive integer; got {n_samples!r}.")
    n_samples = int(n_samples)

    total_rows = len(df)
    if total_rows <= n_samples:
        return df.iloc[:total_rows]

    vals = df[["throttle", "brake", "steering", "d_throttle", "d_steering"]].to_numpy(dtype=np.float64)
    if n_samples < WINDOW_SIZE:
        for start in range(0, total_rows - n_samples + 1, STRIDE_SIZE):
            seg = vals[start : start + n_samples]
            with np.errstate(over="ignore", invalid="ignore"):
                seg_ok = np.all(np.isfinite(seg)) and np.all(np.isfinite(seg.astype(np.float32)))
            if seg_ok and not _is_idle_segment(seg):
                return df.iloc[start : start + n_samples]
        return df.iloc[:n_samples]

    if total_rows < WINDOW_SIZE:
        return df.iloc[:n_samples]

    for start in range(0, total_rows - n_samples + 1, STRIDE_SIZE):
        seg = vals[start : start + n_samples]
        with np.errstate(over="ignore", invalid="ignore"):
            seg_ok = np.all(np.isfinite(seg)) and np.all(np.isfinite(seg.astype(np.float32)))
        if not seg_ok:
            continue
        has_idle = any(
            _is_idle_segment(seg[w0 : w0 + WINDOW_SIZE])
            for w0 in range(0, n_samples - WINDOW_SIZE + 1, STRIDE_SIZE)
        )
        if not has_idle:
            return df.iloc[start : start + n_samples]

    return df.iloc[:n_samples]


def _list_csv_files(folder_path: str):
    """Returns sorted, case-insensitively deduplicated CSV paths in `folder_path`."""
    if not os.path.isdir(folder_path):
        return []
    file_map = {}
    for entry in os.listdir(folder_path):
        if not entry.lower().endswith(".csv"):
            continue
        full_path = os.path.join(folder_path, entry)
        if os.path.isfile(full_path):
            file_map[os.path.normcase(os.path.abspath(full_path))] = full_path
    return sorted(file_map.values())


def _load_first_valid_demo_df(candidates):
    """Returns the first readable candidate DataFrame with at least `WINDOW_SIZE` rows."""
    for candidate_path in candidates:
        try:
            df = _prepare_demo_dataframe(candidate_path)
            if len(df) >= WINDOW_SIZE:
                return df
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, OSError):
            continue
    return None


def run_handover_demo(engine: DrivePrintLiveEngine, duration_auth_sec=15.0, duration_unauth_sec=15.0, speed_multiplier=1.0):
    """
    Runs an unbiased, real-time 20 Hz driver-handover demonstration on unseen Track U:
      - Stage 1: Streams the first active chronological Authorized segment -> AUTHORIZED
      - Stage 2: Seamlessly transitions into an Unauthorized Track U segment without resetting
                 internal smoothing state, matching real-world mid-drive takeover dynamics.
    """
    def _parse_finite_float(val, label):
        if isinstance(val, (bool, np.bool_)) or val is None:
            raise ValueError(f"{label} must be a finite number; got {val!r}.")
        try:
            fval = float(val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a finite number; got {val!r}.") from exc
        if not np.isfinite(fval):
            raise ValueError(f"{label} must be a finite number; got {val!r}.")
        return fval

    auth_sec_val = _parse_finite_float(duration_auth_sec, "duration_auth_sec")
    if auth_sec_val < WINDOW_SECONDS or not np.isfinite(auth_sec_val * SAMPLING_RATE_HZ):
        raise ValueError(
            f"duration_auth_sec must be finite and >= {WINDOW_SECONDS} s "
            f"(with a finite sample count); got {duration_auth_sec!r}."
        )
    unauth_sec_val = _parse_finite_float(duration_unauth_sec, "duration_unauth_sec")
    if unauth_sec_val < WINDOW_SECONDS or not np.isfinite(unauth_sec_val * SAMPLING_RATE_HZ):
        raise ValueError(
            f"duration_unauth_sec must be finite and >= {WINDOW_SECONDS} s "
            f"(with a finite sample count); got {duration_unauth_sec!r}."
        )
    speed_val = _parse_finite_float(speed_multiplier, "speed_multiplier")
    if speed_val <= 0.0:
        raise ValueError(f"Playback speed multiplier must be a finite positive number; got {speed_multiplier!r}.")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "Data")

    # Dynamically discover Track U recordings without hardcoding participant identifiers
    auth_candidates = _list_csv_files(os.path.join(data_dir, "eval Data", "Authorized_U_data"))
    unauth_candidates = sorted(
        _list_csv_files(os.path.join(data_dir, "eval Data", "Closed Set"))
        + _list_csv_files(os.path.join(data_dir, "eval Data", "Open Set"))
    )
    df_auth = _load_first_valid_demo_df(auth_candidates)
    df_unauth = _load_first_valid_demo_df(unauth_candidates)

    if df_auth is None or df_unauth is None:
        all_u = []
        if os.path.isdir(data_dir):
            for root_dir, _, filenames in os.walk(data_dir):
                for fname in filenames:
                    low = fname.lower()
                    if low.endswith(".csv") and "tracku" in low:
                        all_u.append(os.path.join(root_dir, fname))
        all_u.sort()
        for candidate_path in all_u:
            if df_auth is not None and df_unauth is not None:
                break
            try:
                preview_df = pd.read_csv(candidate_path, nrows=5, encoding="utf-8-sig")
                preview_df.columns = [str(c).strip() for c in preview_df.columns]
                preview_df = preview_df.loc[:, ~preview_df.columns.duplicated()]
                if "is_authorized" not in preview_df.columns or preview_df.empty:
                    continue
                auth_vals = (
                    pd.to_numeric(preview_df["is_authorized"], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                auth_vals = auth_vals[auth_vals.isin([0, 1])]
                if auth_vals.empty:
                    continue
                is_auth_val = int(auth_vals.iloc[0])
                if is_auth_val == 1 and df_auth is None:
                    cand_df = _prepare_demo_dataframe(candidate_path)
                    if len(cand_df) >= WINDOW_SIZE:
                        df_auth = cand_df
                elif is_auth_val == 0 and df_unauth is None:
                    cand_df = _prepare_demo_dataframe(candidate_path)
                    if len(cand_df) >= WINDOW_SIZE:
                        df_unauth = cand_df
            except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, OSError):
                continue

    if df_auth is None or df_unauth is None:
        raise FileNotFoundError(
            f"Handover demo requires both an Authorized and an Unauthorized Track U CSV "
            f"with at least {WINDOW_SIZE} valid rows in '{data_dir}'."
        )

    n_auth = int(round(auth_sec_val * SAMPLING_RATE_HZ))
    n_unauth = int(round(unauth_sec_val * SAMPLING_RATE_HZ))
    slice_auth = _select_first_active_slice(df_auth, n_auth)
    slice_unauth = _select_first_active_slice(df_unauth, n_unauth)

    print("=" * 92)
    print("=== DrivePrint Live Simulation: Continuous Biometric Driver Authentication ===")
    print(f"=== Phase 1 ({auth_sec_val:.0f}s): Authorized Driver   -> Continuous Verification              ===")
    print(f"=== Phase 2 ({unauth_sec_val:.0f}s): Unauthorized Driver -> Unbiased Mid-Drive Takeover Test   ===")
    print("=" * 92)

    sleep_dt = DT / max(speed_val, 0.1)

    try:
        print(f"\n{Fore.CYAN}{Style.BRIGHT}>>> [STAGE 1] Authorized driver is driving on Track U...{Style.RESET_ALL}")
        for _, row in slice_auth.iterrows():
            engine.push_sample(
                float(row["throttle"]),
                float(row["brake"]),
                float(row["steering"]),
                float(row["d_throttle"]),
                float(row["d_steering"]),
            )
            time.sleep(sleep_dt)

        print(
            f"\n{Back.MAGENTA}{Fore.WHITE}{Style.BRIGHT}"
            ">>> [DRIVER SWITCH] Unauthorized driver takes control of the vehicle! <<<"
            f"{Style.RESET_ALL}\n"
        )
        # Preserve internal smoothing history across the takeover to reflect real on-device latency
        for _, row in slice_unauth.iterrows():
            engine.push_sample(
                float(row["throttle"]),
                float(row["brake"]),
                float(row["steering"]),
                float(row["d_throttle"]),
                float(row["d_steering"]),
            )
            time.sleep(sleep_dt)

        print("\n" + "=" * 92)
        print("[v] Live Handover Demo Finished Successfully!")
        print("=" * 92)

    except KeyboardInterrupt:
        print("\n[*] Demo stopped by user.")


def main():
    """Parses CLI options, loads the trained model bundle, and launches Forza UDP or Demo mode."""
    parser = argparse.ArgumentParser(
        description="DrivePrint Real-Time Biometric Driver Authentication (Forza UDP & Live Handover Demo)"
    )
    parser.add_argument(
        "--mode",
        choices=["forza", "demo"],
        default=None,
        help="'forza' for live UDP stream on port 5000, 'demo' for Track U driver-handover simulation",
    )
    parser.add_argument("--ip", default="127.0.0.1", help="UDP bind IP for Forza Data Out (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="UDP port for Forza Data Out (default: 5000)")
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold (e.g. 0.50)")
    parser.add_argument("--no-gui", action="store_true", help="Disable floating Tkinter HUD overlay window")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for demo mode (default: 1.0 = real-time)",
    )
    args = parser.parse_args()

    mode = args.mode
    if mode is None:
        print("\nSelect Live Operation Mode:")
        print("  [1] Live Forza Horizon / Motorsport UDP Stream (Port 5000)")
        print("  [2] Live Handover Demo (Unseen Track U with Real-Time Alarm & HUD)")
        try:
            choice = input("Enter choice (1 or 2, default=2): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[*] Cancelled by user.")
            return
        mode = "forza" if choice == "1" else "demo"

    # Validate mode-specific arguments before instantiating the GUI HUD window
    if mode == "forza":
        if isinstance(args.port, (bool, np.bool_)) or not isinstance(args.port, (int, np.integer)) or not (1 <= int(args.port) <= 65535):
            raise ValueError(f"UDP port must be an integer between 1 and 65535; got {args.port!r}.")
    else:
        if isinstance(args.speed, (bool, np.bool_)) or not np.isfinite(args.speed) or float(args.speed) <= 0.0:
            raise ValueError(f"Playback speed multiplier must be a finite positive number; got {args.speed}.")

    bundle = load_or_train_model()
    engine = DrivePrintLiveEngine(bundle, use_gui=not args.no_gui, custom_threshold=args.threshold)
    try:
        if mode == "forza":
            run_live_forza_udp(engine, args.ip, args.port)
        else:
            run_handover_demo(engine, duration_auth_sec=15.0, duration_unauth_sec=15.0, speed_multiplier=args.speed)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
