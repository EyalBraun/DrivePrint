"""
DrivePrint — Forza Data Out 20 Hz Telemetry Logger (sim/forza_logger.py)

Captures real-time driving control inputs (throttle, brake, steering) from Forza Horizon 4/5
or Forza Motorsport over local UDP (127.0.0.1:5000) at a strict phase-locked 20 Hz rate
for a 10-minute recording session, then computes first-order control derivatives
(d_throttle, d_steering) and exports a structured CSV into sim/Data/.
"""

import os
import re
import glob
import time
import errno
import socket
import struct
import pandas as pd

# Local UDP endpoint matching Forza "Data Out" telemetry settings
UDP_IP = "127.0.0.1"
UDP_PORT = 5000

# Fixed 20 Hz sampling configuration (50 ms interval, 10-minute trial = 12,000 samples)
SAMPLING_RATE_HZ = 20
DT = 1.0 / SAMPLING_RATE_HZ
DURATION_SECONDS = 10 * 60
TARGET_SAMPLES = DURATION_SECONDS * SAMPLING_RATE_HZ
MAX_HELD_UDP_TICKS = 2  # Hold at most 2 missed 50 ms ticks (0.10 s) before pausing and rolling back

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


def _is_transient_udp_error(exc: OSError) -> bool:
    """Returns True for transient UDP socket errors (WSAECONNRESET / WSAEMSGSIZE)."""
    if isinstance(exc, ConnectionResetError):
        return True
    if getattr(exc, "winerror", None) in _TRANSIENT_UDP_WINERRORS:
        return True
    return exc.errno in _TRANSIENT_UDP_ERRNOS


def prompt_collection_metadata():
    """
    Interactively prompts the operator for session metadata used to label and route
    the output CSV into the appropriate training or evaluation split folder.
    """
    print("=== DrivePrint Project: Forza 20 Hz Telemetry Logger ===")

    while True:
        raw_name = input("Name: ").strip()
        # Strip ASCII control characters and filesystem-unsafe characters from the driver identifier
        driver_name = re.sub(r'[\x00-\x1f\\/*?:"<>|]', "", raw_name).strip()
        if driver_name:
            break
        print("[!] Please enter a valid driver name.")

    while True:
        raw_auth = input("Authorized (1 = Yes, 0 = No): ").strip().lower()
        if raw_auth in ("1", "yes", "y", "true"):
            is_auth = 1
            break
        if raw_auth in ("0", "no", "n", "false"):
            is_auth = 0
            break
        print("[!] Please enter 1 (Yes) or 0 (No).")

    while True:
        track_name = input("Track (A, B, or U): ").strip().upper()
        if track_name in ("A", "B", "U"):
            break
        print("[!] Please enter A, B, or U.")

    while True:
        raw_set = input("Closed/Open (closed / open): ").strip().lower()
        if raw_set in ("closed", "c"):
            set_type = "closed"
            break
        if raw_set in ("open", "o"):
            set_type = "open"
            break
        # Default authorized owner sessions to "closed" if left blank
        if is_auth == 1 and raw_set == "":
            set_type = "closed"
            break
        print("[!] Please enter 'closed' or 'open'.")

    return driver_name, is_auth, track_name, set_type


def resolve_output_destination(base_data_dir, driver_name, is_auth, track_name, set_type):
    """
    Routes the recording into the structured split hierarchy under sim/Data/ and
    generates a collision-safe filename:
      - Tracks A & B (closed-set drivers) -> Training Data/
      - Track U (authorized owner)        -> eval Data/Authorized_U_data/
      - Track U (seen impostors)          -> eval Data/Closed Set/
      - Unseen impostors (open set)       -> eval Data/Open Set/
    Authorized sessions automatically increment _Run<N> per track across folders.
    """
    if is_auth == 1:
        if track_name == "U":
            target_dir = os.path.join(base_data_dir, "eval Data", "Authorized_U_data")
        else:
            target_dir = os.path.join(base_data_dir, "Training Data")
    else:
        if set_type == "open":
            target_dir = os.path.join(base_data_dir, "eval Data", "Open Set")
        else:
            if track_name == "U":
                target_dir = os.path.join(base_data_dir, "eval Data", "Closed Set")
            else:
                target_dir = os.path.join(base_data_dir, "Training Data")

    os.makedirs(target_dir, exist_ok=True)

    if is_auth == 1:
        # Scan all existing CSV files to find the next sequential run number for this track
        pattern = re.compile(
            rf"^driveprint_{re.escape(driver_name)}_Track{re.escape(track_name)}_Run(\d+)\.csv$",
            re.IGNORECASE,
        )
        existing_runs = []
        escaped_base_dir = glob.escape(base_data_dir)
        for csv_path in glob.glob(os.path.join(escaped_base_dir, "**", "*.csv"), recursive=True):
            match = pattern.match(os.path.basename(csv_path))
            if match:
                existing_runs.append(int(match.group(1)))

        run_num = max(existing_runs, default=0) + 1
        filepath = os.path.join(target_dir, f"driveprint_{driver_name}_Track{track_name}_Run{run_num}.csv")
        while os.path.exists(filepath):
            run_num += 1
            filepath = os.path.join(target_dir, f"driveprint_{driver_name}_Track{track_name}_Run{run_num}.csv")
    else:
        run_num = 1
        base_filename = f"driveprint_{driver_name}_Track{track_name}"
        filepath = os.path.join(target_dir, f"{base_filename}.csv")
        # Increment numeric suffix and run_num if another session shares the same name and track
        suffix = 2
        while os.path.exists(filepath):
            filepath = os.path.join(target_dir, f"{base_filename}_{suffix}.csv")
            run_num = suffix
            suffix += 1

    return filepath, run_num


def parse_forza_controls(packet: bytes):
    """
    Decodes normalized [throttle, brake, steering] and the active race flag from a
    Forza "Dash" UDP packet:
      - Forza Horizon 4/5 Dash packet (323 or 324 bytes): Accel @ 315, Brake @ 316, Steer @ 320
      - Forza Motorsport 7 / (2023) Dash packet (311 or 331 bytes): Accel @ 303, Brake @ 304, Steer @ 308
    Rejects all other packet lengths.
    """
    n = len(packet)
    if n not in VALID_FORZA_SIZES:
        return False, 0.0, 0.0, 0.0

    is_race_on = struct.unpack_from("<i", packet, 0)[0] == 1

    if n in (323, 324):
        accel_raw = packet[315]
        brake_raw = packet[316]
        steer_raw = struct.unpack_from("<b", packet, 320)[0]
    else:
        accel_raw = packet[303]
        brake_raw = packet[304]
        steer_raw = struct.unpack_from("<b", packet, 308)[0]

    throttle = max(0.0, min(1.0, accel_raw / 255.0))
    brake = max(0.0, min(1.0, brake_raw / 255.0))
    steering = max(-1.0, min(1.0, steer_raw / 127.0))
    return is_race_on, throttle, brake, steering


def record_telemetry():
    """
    Main 20 Hz telemetry recording loop. Waits for active driving packets before starting
    the 10-minute timer, pauses cleanly if the Forza menu is opened, and writes the
    resulting time-series dataset with control derivatives to CSV.
    """
    driver_name, is_auth, track_name, set_type = prompt_collection_metadata()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_data_dir = os.path.join(script_dir, "Data")
    filepath, run_num = resolve_output_destination(
        base_data_dir, driver_name, is_auth, track_name, set_type
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((UDP_IP, UDP_PORT))
    except OSError as exc:
        sock.close()
        raise OSError(
            f"Could not bind UDP socket on {UDP_IP}:{UDP_PORT} ({exc}). "
            "Close any running live_guard.py or logger instance using this port."
        ) from exc
    sock.setblocking(False)

    data_log = []

    print("\n--- Preparing 10-Minute Recording ---")
    if is_auth == 1:
        print(f"Driver: {driver_name} (Authorized) | Track: {track_name} | Auto-Run: {run_num}")
    else:
        print(f"Driver: {driver_name} (Unauthorized - {set_type.capitalize()} Set) | Track: {track_name}")
    print(f"Target File: {filepath}")
    print("[*] Waiting for active Forza telemetry (open Forza and unpause to begin 10-min timer)...")

    recording_started = False
    was_paused = False
    missed_udp_ticks = 0  # Counts consecutive 50 ms ticks without incoming Forza packets
    held_ticks = 0        # Counts uncommitted synthetic held rows appended during a brief dropout
    last_controls = (0.0, 0.0, 0.0)
    next_sample_time = time.perf_counter()

    try:
        while len(data_log) < TARGET_SAMPLES:
            current_time = time.perf_counter()
            if current_time < next_sample_time:
                time.sleep(min(0.002, max(0.0, next_sample_time - current_time)))
                continue

            # Advance next tick without cumulative timing drift or immediate back-to-back catch-up ticks
            next_sample_time += DT
            if next_sample_time <= current_time:
                next_sample_time = current_time + DT

            # Drain OS UDP socket buffer, retaining only the freshest valid Forza packet
            latest_data = None
            while True:
                try:
                    data, _ = sock.recvfrom(4096)
                    if len(data) in VALID_FORZA_SIZES:
                        latest_data = data
                except BlockingIOError:
                    break
                except OSError as exc:
                    if _is_transient_udp_error(exc):
                        break
                    raise

            if latest_data is not None:
                prev_missed_ticks = missed_udp_ticks
                missed_udp_ticks = 0
                is_race_on, throttle, brake, steering = parse_forza_controls(latest_data)

                if not is_race_on:
                    if held_ticks > 0:
                        del data_log[-held_ticks:]
                        held_ticks = 0
                    was_paused = True
                    continue

                held_ticks = 0
                if not recording_started:
                    recording_started = True
                    was_paused = False
                    print("[+] Active driving telemetry detected! 10-minute recording started...")

                last_controls = (throttle, brake, steering)
                is_resumed = was_paused or (prev_missed_ticks >= 2)
            else:
                # Before driving begins or while paused in menus, keep waiting
                if not recording_started or was_paused:
                    continue
                missed_udp_ticks += 1
                # Pause cleanly and roll back uncommitted held rows if UDP stream drops beyond brief hold
                if missed_udp_ticks > MAX_HELD_UDP_TICKS:
                    if held_ticks > 0:
                        del data_log[-held_ticks:]
                        held_ticks = 0
                    missed_udp_ticks = 0
                    was_paused = True
                    print("[!] Forza UDP stream interrupted. Pausing until packets resume...")
                    continue
                # Hold previous valid sample briefly across a transient 50-100 ms UDP hiccup
                throttle, brake, steering = last_controls
                held_ticks += 1
                is_resumed = False

            sample_idx = len(data_log)
            data_log.append({
                "timestamp_s": round(sample_idx * DT, 3),
                "driver_name": driver_name,
                "is_authorized": is_auth,
                "track": track_name,
                "run_number": run_num,
                "throttle": round(throttle, 4),
                "brake": round(brake, 4),
                "steering": round(steering, 4),
                "_resumed": is_resumed,
            })
            was_paused = False

        if len(data_log) >= TARGET_SAMPLES:
            print("\n[+] 10 minutes (12,000 samples) reached. Stopping recording.")

    except KeyboardInterrupt:
        if held_ticks > 0:
            del data_log[-held_ticks:]
            held_ticks = 0
        print("\n[!] Recording manually interrupted by user.")

    finally:
        sock.close()

        if len(data_log) > 0:
            df = pd.DataFrame(data_log)

            # Compute first-order rate of change per second (20 Hz fixed step)
            d_th = (df["throttle"].diff() / DT).fillna(0.0)
            d_st = (df["steering"].diff() / DT).fillna(0.0)

            # Zero out single-frame derivative discontinuities right after unpausing or UDP gaps
            resume_mask = df["_resumed"].astype(bool)
            if resume_mask.any():
                d_th.loc[resume_mask] = 0.0
                d_st.loc[resume_mask] = 0.0

            df["d_throttle"] = d_th.round(4)
            df["d_steering"] = d_st.round(4)

            columns_order = [
                "timestamp_s", "driver_name", "is_authorized", "track", "run_number",
                "throttle", "brake", "steering", "d_throttle", "d_steering",
            ]
            df = df[columns_order]
            df.to_csv(filepath, index=False)

            print("\n--- Final Recorded Telemetry Data (Preview) ---")
            print(df.head(5))
            print(f"\n[v] Saved {len(df)} samples to {filepath}")
        else:
            print("\n[x] No data was recorded. Check Forza UDP settings and ensure the game is unpaused.")


if __name__ == "__main__":
    record_telemetry()
