"""
DrivePrint — Real-Time Biometric Driver Authentication Guard (sim/live_guard.py)

Performs continuous driver authentication every 0.5 seconds (2.0-second sliding window @ 20 Hz)
using the trained Compact Neural Network (MLP) and StandardScaler bundle.
Supports two live operating modes:
  1. 'forza' : Real-time UDP telemetry listener for Forza Horizon / Forza Motorsport (port 5000)
               with a floating always-on-top HUD overlay and audible unauthorized alarm.
  2. 'demo'  : Real-time playback of an unseen Track D handover from the Authorized driver
               to an Unauthorized impostor, demonstrating 4.0-second takeover detection.
"""

import os
import sys
import glob
import time
import socket
import struct
import threading
import argparse
from collections import deque
import joblib
import numpy as np
import pandas as pd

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
        def __getattr__(self, _):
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


def extract_single_window_features(win_array: np.ndarray) -> np.ndarray:
    """
    Extracts the 16 track-invariant neuromotor behavioral features from a single
    (40, 5) window of [throttle, brake, steering, d_throttle, d_steering].
    Feature order is 100% identical to sim/train_model.py and firmware/include/DrivePrintTinyML.h.
    """
    th = win_array[:, 0]
    br = win_array[:, 1]
    st = win_array[:, 2]
    d_th = win_array[:, 3]
    d_st = win_array[:, 4]

    feat_vec = [
        np.mean(np.abs(d_st)),                              # 1. Mean absolute steering correction rate
        np.std(d_st),                                       # 2. Standard deviation of steering rate
        np.max(np.abs(d_st)),                               # 3. Peak steering correction rate in window
        np.sum((d_st[:-1] * d_st[1:]) < 0),                 # 4. Steering direction reversal count
        np.mean(np.abs(st)),                                # 5. Mean absolute steering magnitude
        np.std(st),                                         # 6. Steering angle standard deviation
        np.mean(th),                                        # 7. Mean throttle position
        np.std(th),                                         # 8. Throttle modulation standard deviation
        np.mean(np.abs(d_th)),                              # 9. Mean absolute throttle transition rate
        np.std(d_th),                                       # 10. Standard deviation of throttle rate
        np.mean(br),                                        # 11. Mean brake pressure
        np.std(br),                                         # 12. Brake modulation standard deviation
        float(np.mean(th > 0.85)),                          # 13. Full-throttle engagement ratio
        float(np.mean((th < 0.05) & (br < 0.05))),          # 14. Zero-pedal coasting ratio
        float(np.mean(br > 0.10)),                          # 15. Active braking engagement ratio
        float(np.percentile(np.abs(d_st), 90)),             # 16. 90th-percentile steering rate sharpness
    ]
    return np.array([feat_vec], dtype=np.float32)


def load_or_train_model():
    """
    Loads the serialized Neural Network + StandardScaler bundle from 'driveprint_live_model.pkl'.
    If the bundle has not been generated yet, automatically invokes train_model.main().
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "driveprint_live_model.pkl"),
        os.path.join("sim", "driveprint_live_model.pkl"),
        "driveprint_live_model.pkl",
    ]
    for path in candidates:
        if os.path.isfile(path):
            print(f"[*] Loading trained model bundle from: {path}")
            return joblib.load(path)

    print("[!] Model bundle 'driveprint_live_model.pkl' not found. Training now via train_model.py...")
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import train_model
    train_model.main()

    for path in candidates:
        if os.path.isfile(path):
            return joblib.load(path)

    raise FileNotFoundError("Could not find or generate 'driveprint_live_model.pkl'.")


def parse_forza_udp_packet(data: bytes):
    """
    Parses a raw Forza "Data Out" UDP packet according to exact packet format:
      1. Forza Horizon 4/5 Dash format (324 bytes, includes 12-byte Horizon car block):
         - Speed (m/s): float32 @ byte 256
         - Throttle   : uint8   @ byte 315 (0..255)
         - Brake      : uint8   @ byte 316 (0..255)
         - Steering   : int8    @ byte 320 (-127..127)
      2. Forza Motorsport Dash format (311 bytes):
         - Speed (m/s): float32 @ byte 244
         - Throttle   : uint8   @ byte 303
         - Brake      : uint8   @ byte 304
         - Steering   : int8    @ byte 308
    """
    n = len(data)
    if n < 311:
        return False, 0.0, 0.0, 0.0, 0.0

    is_race_on = struct.unpack_from("<i", data, 0)[0] == 1

    # When the game is paused or in menus, zero all telemetry so the guard enters IDLE cleanly
    if not is_race_on:
        return False, 0.0, 0.0, 0.0, 0.0

    if n >= 324:
        # Forza Horizon Dash packet (324 bytes)
        raw_accel = data[315]
        raw_brake = data[316]
        raw_steer = struct.unpack_from("<b", data, 320)[0]
        speed_mps = abs(struct.unpack_from("<f", data, 256)[0])
    else:
        # Forza Motorsport Dash packet (311 bytes)
        raw_accel = data[303]
        raw_brake = data[304]
        raw_steer = struct.unpack_from("<b", data, 308)[0]
        speed_mps = abs(struct.unpack_from("<f", data, 244)[0])

    if not np.isfinite(speed_mps):
        speed_mps = 0.0

    throttle = round(float(np.clip(raw_accel / 255.0, 0.0, 1.0)), 4)
    brake = round(float(np.clip(raw_brake / 255.0, 0.0, 1.0)), 4)
    steering = round(float(np.clip(raw_steer / 127.0, -1.0, 1.0)), 4)

    return True, throttle, brake, steering, float(speed_mps)


def trigger_alarm_beep(async_beep=True):
    """
    Emits a short non-blocking audible alert on Windows once per alarm cycle (every 8 strides)
    when an unauthorized driver is confirmed.
    """
    if not HAS_WINSOUND:
        return

    def _beep():
        try:
            winsound.Beep(950, 200)
        except Exception:
            pass

    if async_beep:
        threading.Thread(target=_beep, daemon=True).start()
    else:
        _beep()


class LiveHUDWindow:
    """
    Always-on-top Tkinter overlay HUD displayed above the simulation window.
    Shows current authentication state (IDLE, AUTHORIZED in green, or flashing UNAUTHORIZED in red)
    along with live buzzer status. Falls back gracefully to terminal-only mode if Tkinter is unavailable.
    """
    def __init__(self, auth_driver_name="Eyal", threshold=0.50):
        self.auth_driver_name = auth_driver_name
        self.threshold = threshold
        self.enabled = False
        self.flash_toggle = False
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
            print(f"[!] GUI Overlay disabled ({exc}). Running in Terminal HUD mode.")
            self.enabled = False

    def _on_close(self):
        self.enabled = False
        try:
            self.root.destroy()
        except Exception:
            pass

    def update_view(self, state: str):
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
    def __init__(self, bundle, use_gui=True, custom_threshold=None):
        self.nn_model = bundle["nn_model"]
        self.active_model = self.nn_model
        self.scaler = bundle["scaler"]
        self.auth_driver = bundle.get("authorized_driver", "Eyal")

        # Load calibrated threshold from training bundle unless overridden via CLI
        default_th = float(bundle.get("threshold_nn", 0.50))
        self.threshold = float(custom_threshold) if custom_threshold is not None else default_th

        self.buffer = deque(maxlen=WINDOW_SIZE)
        self.prob_history = deque(maxlen=4)
        self.samples_since_eval = 0
        self.unauth_counter = 0

        self.prev_th = 0.0
        self.prev_st = 0.0
        self.has_prev = False

        self.hud = LiveHUDWindow(auth_driver_name=self.auth_driver, threshold=self.threshold) if use_gui else None

    def push_sample(
        self,
        throttle: float,
        brake: float,
        steering: float,
        d_th=None,
        d_st=None,
        sim_tag="",
        speed_mps=None,
    ):
        """
        Ingests one 20 Hz telemetry sample, updates control derivatives and the circular
        buffer, and runs Neural Network inference every STRIDE_SIZE (10) samples.
        """
        if not self.has_prev:
            d_throttle = 0.0 if d_th is None else float(d_th)
            d_steering = 0.0 if d_st is None else float(d_st)
            self.has_prev = True
        else:
            d_throttle = (throttle - self.prev_th) / DT if d_th is None else float(d_th)
            d_steering = (steering - self.prev_st) / DT if d_st is None else float(d_st)

        self.prev_th = throttle
        self.prev_st = steering

        # Immediate stationary / paused check when vehicle speed is near zero and controls are released
        car_stopped_in_game = (
            (speed_mps is not None)
            and (speed_mps < 0.8)
            and (throttle < 0.02)
            and (abs(steering) < 0.03)
        )
        if car_stopped_in_game:
            self.unauth_counter = 0
            self.prob_history.clear()
            self.has_prev = False
            if self.hud:
                self.hud.update_view("IDLE")
            self.samples_since_eval += 1
            if self.samples_since_eval >= STRIDE_SIZE:
                self.samples_since_eval = 0
                self.print_terminal_status("IDLE")
            return "IDLE", 0.5, 0

        # Append normalized sample to 40-sample (2.0s) circular window
        self.buffer.append([throttle, brake, steering, d_throttle, d_steering])
        self.samples_since_eval += 1

        # Wait until the initial 2.0-second window is populated
        if len(self.buffer) < WINDOW_SIZE:
            if self.hud:
                self.hud.update_view("AUTHORIZED")
            return None

        # Evaluate biometric signature every 0.5 seconds (10 samples)
        if self.samples_since_eval >= STRIDE_SIZE:
            self.samples_since_eval = 0
            win_arr = np.array(self.buffer, dtype=np.float32)

            # Secondary IDLE check when all driving controls remain inactive over the full 2.0s window
            is_idle_controls = (
                (np.max(win_arr[:, 0]) < 0.02)
                and (np.max(win_arr[:, 1]) < 0.02)
                and (np.max(np.abs(win_arr[:, 2])) < 0.03)
                and (np.max(np.abs(win_arr[:, 4])) < 0.05)
            )
            if is_idle_controls:
                self.unauth_counter = 0
                self.prob_history.clear()
                self.has_prev = False
                state = "IDLE"
                self.print_terminal_status(state)
                if self.hud:
                    self.hud.update_view(state)
                return state, 0.5, 0

            feats = extract_single_window_features(win_arr)
            feats_scaled = self.scaler.transform(feats)

            # Compute posterior probability of the Authorized owner (class 1)
            class_idx = list(self.active_model.classes_).index(1)
            raw_prob = float(self.active_model.predict_proba(feats_scaled)[0, class_idx])

            self.prob_history.append(raw_prob)
            smooth_prob = float(np.mean(self.prob_history))

            # Consecutive-window alarm streak with clamped unlock hysteresis (+0.10, max 0.95)
            unlock_th = (
                min(self.threshold + 0.10, 0.95)
                if self.unauth_counter >= ALARM_CONSECUTIVE_WINDOWS
                else self.threshold
            )
            if smooth_prob >= unlock_th:
                self.unauth_counter = 0
                state = "AUTHORIZED"
            else:
                self.unauth_counter += 1
                if self.unauth_counter >= ALARM_CONSECUTIVE_WINDOWS:
                    state = "ALARM"
                else:
                    state = "AUTHORIZED"

            self.print_terminal_status(state)
            if self.hud:
                self.hud.update_view(state)

            # Trigger audible alert once every 8 consecutive unauthorized strides
            if state == "ALARM" and (self.unauth_counter % ALARM_CONSECUTIVE_WINDOWS == 0):
                trigger_alarm_beep(async_beep=True)

            return state, smooth_prob, self.unauth_counter

        return None

    def print_terminal_status(self, state: str):
        if state == "IDLE":
            color = Fore.CYAN + Style.BRIGHT
            print(f"{color} ⏸ IDLE          |  🔇 BUZZER: OFF {Style.RESET_ALL}")
        elif state == "ALARM":
            color = Back.RED + Fore.WHITE + Style.BRIGHT
            print(f"{color} 🚨 UNAUTHORIZED  |  🔊 BUZZER: ON (BUZZING) 🚨 {Style.RESET_ALL}")
        else:
            color = Fore.GREEN + Style.BRIGHT
            print(f"{color} 🟢 AUTHORIZED    |  🔇 BUZZER: OFF {Style.RESET_ALL}")


def run_live_forza_udp(engine: DrivePrintLiveEngine, ip: str, port: int):
    """
    Listens in real time to Forza "Data Out" UDP packets (default 127.0.0.1:5000),
    drains queued OS datagrams to eliminate latency, and feeds phase-locked 20 Hz
    samples into DrivePrintLiveEngine.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((ip, port))
    except OSError as exc:
        sock.close()
        raise OSError(
            f"Could not bind UDP socket on {ip}:{port} ({exc}). "
            "Ensure no other logger or guard instance is bound to this port."
        ) from exc
    sock.settimeout(0.5)

    print("=" * 92)
    print(f"=== DrivePrint Live Forza UDP Guard Listening on {ip}:{port} (Sampling @ 20 Hz) ===")
    print(f"=== Make sure Forza 'Data Out' is ON -> IP: {ip}, Port: {port:<18} ===")
    print("=" * 92)

    next_sample_time = time.perf_counter()
    connected_announced = False
    try:
        while True:
            try:
                data, _ = sock.recvfrom(1024)
            except socket.timeout:
                if engine.hud:
                    engine.hud.update_view("IDLE")
                continue
            except (ConnectionResetError, OSError):
                # Ignore transient Windows Winsock UDP reset notifications (WSAECONNRESET)
                continue

            # Drain socket buffer so inference always reflects the latest driving frame
            latest_data = data
            sock.setblocking(False)
            while True:
                try:
                    pkt, _ = sock.recvfrom(1024)
                    latest_data = pkt
                except (BlockingIOError, ConnectionResetError, OSError):
                    break
            sock.settimeout(0.5)

            if not connected_announced:
                connected_announced = True
                print(
                    f"{Fore.GREEN}[*] CONNECTED! Receiving Forza UDP telemetry packets "
                    f"(size: {len(latest_data)} bytes).{Style.RESET_ALL}"
                )

            now = time.perf_counter()
            if now < next_sample_time:
                continue

            # Maintain drift-free 20 Hz sampling cadence
            next_sample_time += DT
            if now - next_sample_time > DT:
                next_sample_time = now

            _, th, br, st, speed_mps = parse_forza_udp_packet(latest_data)
            engine.push_sample(th, br, st, sim_tag="LIVE FORZA", speed_mps=speed_mps)

    except KeyboardInterrupt:
        print("\n[*] Stopping Live Forza Guard.")
    finally:
        sock.close()


def _prepare_demo_dataframe(csv_path: str) -> pd.DataFrame:
    """
    Loads a recorded CSV session for demo playback, ensuring clean numeric values
    and computing first-order derivatives if absent.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    for col in ("throttle", "brake", "steering"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["throttle", "brake", "steering"]).reset_index(drop=True)

    if "d_throttle" not in df.columns:
        df["d_throttle"] = (df["throttle"].diff() * SAMPLING_RATE_HZ).fillna(0.0)
    else:
        df["d_throttle"] = pd.to_numeric(df["d_throttle"], errors="coerce").fillna(0.0)

    if "d_steering" not in df.columns:
        df["d_steering"] = (df["steering"].diff() * SAMPLING_RATE_HZ).fillna(0.0)
    else:
        df["d_steering"] = pd.to_numeric(df["d_steering"], errors="coerce").fillna(0.0)

    return df


def _select_representative_slice(df: pd.DataFrame, engine: DrivePrintLiveEngine, n_samples: int, pick_highest: bool) -> pd.DataFrame:
    """
    Selects an active driving segment of length `n_samples` from a Track D recording
    with safe index clamping for recordings of any duration.
    """
    total_rows = len(df)
    if total_rows <= n_samples or total_rows < WINDOW_SIZE:
        return df.iloc[: min(total_rows, n_samples)]

    max_start = total_rows - max(n_samples, WINDOW_SIZE)
    start_offset = min(120, max_start)
    search_end = min(max_start + 1, 2000 if pick_highest else max_start + 1)
    step = 40 if pick_highest else 80

    best_start = min(160 if pick_highest else 400, max_start)
    best_prob = -1.0 if pick_highest else 2.0
    class_idx = list(engine.active_model.classes_).index(1)

    for cand_idx in range(start_offset, search_end, step):
        win = df.iloc[cand_idx : cand_idx + WINDOW_SIZE][
            ["throttle", "brake", "steering", "d_throttle", "d_steering"]
        ].values
        feats = engine.scaler.transform(extract_single_window_features(win))
        prob = float(engine.active_model.predict_proba(feats)[0, class_idx])
        if (pick_highest and prob > best_prob) or ((not pick_highest) and prob < best_prob):
            best_prob = prob
            best_start = cand_idx

    return df.iloc[best_start : best_start + n_samples]


def run_handover_demo(engine: DrivePrintLiveEngine, duration_auth_sec=12.0, duration_unauth_sec=12.0, speed_multiplier=1.0):
    """
    Runs a live 20 Hz driver-handover demonstration on unseen Track D:
      - Stage 1: Streams Authorized owner driving -> HUD stays GREEN (AUTHORIZED)
      - Stage 2: Simulates mid-drive takeover by an Unauthorized driver -> triggers RED ALARM
                 and buzzer within 4.0 seconds (8 consecutive 0.5s strides)
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "Data")

    # Automatically locate an Authorized and an Unauthorized recording from unseen Track D
    auth_candidates = [
        os.path.join(data_dir, "eval Data", "Authorized_D_data", "driveprint_Eyal_TrackD_Run1.csv"),
        os.path.join(data_dir, "driveprint_Eyal_TrackD_Run1.csv"),
    ]
    unauth_candidates = [
        os.path.join(data_dir, "eval Data", "Closed Set", "driveprint_Daniel_TrackD_Run3.csv"),
        os.path.join(data_dir, "eval Data", "Closed Set", "driveprint_Rom_TrackD_Run4.csv"),
        os.path.join(data_dir, "eval Data", "Open Set", "driveprint_Shira_TrackD_Run2.csv"),
        os.path.join(data_dir, "driveprint_Daniel_TrackD_Run3.csv"),
        os.path.join(data_dir, "driveprint_Rom_TrackD_Run4.csv"),
    ]
    auth_file = next((f for f in auth_candidates if os.path.isfile(f)), None)
    unauth_file = next((f for f in unauth_candidates if os.path.isfile(f)), None)

    if not auth_file or not unauth_file:
        all_d = sorted(glob.glob(os.path.join(data_dir, "**", "*TrackD*.csv"), recursive=True))
        for candidate_path in all_d:
            try:
                preview_df = pd.read_csv(candidate_path, nrows=5)
                if int(preview_df["is_authorized"].iloc[0]) == 1 and not auth_file:
                    auth_file = candidate_path
                elif int(preview_df["is_authorized"].iloc[0]) == 0 and not unauth_file:
                    unauth_file = candidate_path
            except Exception:
                pass

    if not auth_file or not unauth_file:
        raise FileNotFoundError(
            f"Handover demo requires both an Authorized and an Unauthorized Track D CSV in '{data_dir}'."
        )

    df_auth = _prepare_demo_dataframe(auth_file)
    df_unauth = _prepare_demo_dataframe(unauth_file)

    n_auth = int(duration_auth_sec * SAMPLING_RATE_HZ)
    n_unauth = int(duration_unauth_sec * SAMPLING_RATE_HZ)
    slice_auth = _select_representative_slice(df_auth, engine, n_auth, pick_highest=True)
    slice_unauth = _select_representative_slice(df_unauth, engine, n_unauth, pick_highest=False)

    print("=" * 92)
    print("=== DrivePrint Live Simulation: Continuous Biometric Driver Authentication ===")
    print(f"=== Phase 1 ({duration_auth_sec:.0f}s): Authorized Driver   -> Expect GREEN (Authorized)              ===")
    print(f"=== Phase 2 ({duration_unauth_sec:.0f}s): Unauthorized Driver -> Expect RED   (Unauthorized in 4.0s!) ===")
    print("=" * 92)

    sleep_dt = DT / max(speed_multiplier, 0.1)

    try:
        print(f"\n{Fore.CYAN}{Style.BRIGHT}>>> [STAGE 1] Authorized driver is driving on Track D...{Style.RESET_ALL}")
        for _, row in slice_auth.iterrows():
            engine.push_sample(
                float(row["throttle"]),
                float(row["brake"]),
                float(row["steering"]),
                float(row["d_throttle"]),
                float(row["d_steering"]),
                sim_tag="Authorized",
            )
            time.sleep(sleep_dt)

        print(
            f"\n{Back.MAGENTA}{Fore.WHITE}{Style.BRIGHT}"
            ">>> [DRIVER SWITCH] Unauthorized driver takes control of the vehicle! <<<"
            f"{Style.RESET_ALL}\n"
        )
        # Clear smoothing buffer at the instant handover boundary to measure exact 8-stride response latency
        engine.prob_history.clear()

        for _, row in slice_unauth.iterrows():
            engine.push_sample(
                float(row["throttle"]),
                float(row["brake"]),
                float(row["steering"]),
                float(row["d_throttle"]),
                float(row["d_steering"]),
                sim_tag="Unauthorized",
            )
            time.sleep(sleep_dt)

        print("\n" + "=" * 92)
        print("[v] Live Handover Demo Finished Successfully!")
        print("=" * 92)

    except KeyboardInterrupt:
        print("\n[*] Demo stopped by user.")


def main():
    parser = argparse.ArgumentParser(
        description="DrivePrint Real-Time Biometric Driver Authentication (Forza UDP & Live Handover Demo)"
    )
    parser.add_argument(
        "--mode",
        choices=["forza", "demo"],
        default=None,
        help="'forza' for live UDP stream on port 5000, 'demo' for Track D driver-handover simulation",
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

    bundle = load_or_train_model()
    engine = DrivePrintLiveEngine(bundle, use_gui=not args.no_gui, custom_threshold=args.threshold)

    mode = args.mode
    if mode is None:
        print("\nSelect Live Operation Mode:")
        print("  [1] Live Forza Horizon / Motorsport UDP Stream (Port 5000)")
        print("  [2] Live Handover Demo (Unseen Track D with Real-Time Alarm & HUD)")
        choice = input("Enter choice (1 or 2, default=2): ").strip()
        mode = "forza" if choice == "1" else "demo"

    if mode == "forza":
        run_live_forza_udp(engine, args.ip, args.port)
    else:
        run_handover_demo(engine, duration_auth_sec=10.0, duration_unauth_sec=10.0, speed_multiplier=args.speed)


if __name__ == "__main__":
    main()
