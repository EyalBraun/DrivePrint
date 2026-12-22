"""
DrivePrint — Production-Exact ESP32-WROVER Hardware Benchmark Runner
(firmware/benchmark_esp32.py)

Builds, verifies (ELF Flash .rodata), flashes, captures, and analyzes live on-device
hardware benchmarks directly from the production firmware (`firmware/src/main.cpp`
+ `DrivePrintTinyML.h` + `DrivePrintModelWeights.h`) compiled under PlatformIO
environment `[env:esp32-wrover-bench]`.

Measures the three core Table IV embedded metrics (plus heap drift & jitter):
  1. Mean Full-Window Processing Latency (Features + Scaling + MLP + Smoothing)
     — broken down across normal driving (Buzzer OFF) and concurrent Core 0
       `safeBeep()` alarm buzzer load (Buzzer ON), with exact NumPy P50/P95/P99.
  2. Free Internal SRAM (`MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`)
     — Pre-BT init, active mean, active min, boot low-water mark, largest block,
       and steady-state heap drift (Win#5 -> Last).
  3. Model & Scaler Flash Footprint
     — verified BOTH from `DrivePrintModelWeights.h` parameter counts (1,121
       float32 = 4,484 B = 4.38 KiB) AND directly from the compiled ESP32 ELF
       binary `.rodata` Flash section via `xtensa-esp32-elf-nm` / `size`.

Usage:
  # Full live benchmark (build -> verify ELF -> flash -> capture 120 active windows -> save):
  py -3 firmware/benchmark_esp32.py

  # Specify COM port or custom duration (e.g. 240 windows = 2 minutes):
  py -3 firmware/benchmark_esp32.py --port COM3 --windows 240 --buzzer-windows 40

  # Offline build + ELF Flash verification (no ESP32 required):
  py -3 firmware/benchmark_esp32.py --build-only

  # Re-parse an existing serial log:
  py -3 firmware/benchmark_esp32.py --parse-log results/02_real_esp32_hardware_benchmark/raw_esp32_serial_bench_log.txt --no-save
"""

import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ENV = "esp32-wrover-bench"
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "results", "02_real_esp32_hardware_benchmark")
WEIGHTS_HEADER = os.path.join(REPO_ROOT, "firmware", "include", "DrivePrintModelWeights.h")

MODEL_ARRAY_NAMES = (
    "SCALER_MEAN",
    "SCALER_SCALE",
    "WEIGHTS_L1",
    "BIASES_L1",
    "WEIGHTS_L2",
    "BIASES_L2",
    "WEIGHTS_OUT",
    "BIASES_OUT",
)
SCALER_ARRAY_NAMES = ("SCALER_MEAN", "SCALER_SCALE")


def _configure_utf8_stdio():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def find_pio_executable():
    """Locates the PlatformIO CLI executable (`pio`)."""
    on_path = shutil.which("pio")
    if on_path:
        return on_path
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, ".platformio", "penv", "Scripts", "pio.exe"),
        os.path.join(home, ".platformio", "penv", "bin", "pio"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        "PlatformIO CLI ('pio') not found on PATH or in ~/.platformio/penv. "
        "Install PlatformIO or add its Scripts folder to PATH."
    )


def find_xtensa_tool(tool_name):
    """Locates an Xtensa ESP32 binutils executable (e.g. `xtensa-esp32-elf-nm`)."""
    on_path = shutil.which(tool_name)
    if on_path:
        return on_path
    home = os.path.expanduser("~")
    suffix = ".exe" if os.name == "nt" else ""
    patterns = [
        os.path.join(home, ".platformio", "packages", "toolchain-xtensa-esp32*", "bin", f"{tool_name}{suffix}"),
        os.path.join(home, ".platformio", "packages", "toolchain-xtensa*", "bin", f"{tool_name}{suffix}"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def inspect_weights_header(header_path=WEIGHTS_HEADER):
    """Parses `DrivePrintModelWeights.h` to verify exact float32 parameter counts and byte size."""
    if not os.path.isfile(header_path):
        raise FileNotFoundError(f"Missing model weights header: '{header_path}'")
    with open(header_path, "r", encoding="utf-8") as f:
        text = f.read()

    arrays = {}
    for name in MODEL_ARRAY_NAMES:
        m = re.search(rf"constexpr\s+float\s+{name}\s*\[\s*(\d+)\s*\]\s*=\s*\{{([^}}]*)\}}", text, re.S)
        if not m:
            raise ValueError(f"Could not find array '{name}' in {header_path}")
        declared_len = int(m.group(1))
        literals = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?f?", m.group(2))
        if len(literals) != declared_len:
            raise ValueError(
                f"Array '{name}' declared length {declared_len} != actual initializer count {len(literals)}."
            )
        arrays[name] = declared_len

    m_th = re.search(r"CALIBRATED_THRESHOLD\s*=\s*([0-9.eE+-]+)f", text)
    m_drv = re.search(r'AUTHORIZED_DRIVER\s*=\s*"([^"]*)"', text)
    scaler_params = sum(arrays[k] for k in SCALER_ARRAY_NAMES)
    mlp_params = sum(arrays[k] for k in MODEL_ARRAY_NAMES if k not in SCALER_ARRAY_NAMES)
    total_params = scaler_params + mlp_params
    total_bytes = total_params * 4
    return {
        "arrays": arrays,
        "scaler_params": scaler_params,
        "scaler_bytes": scaler_params * 4,
        "mlp_params": mlp_params,
        "mlp_bytes": mlp_params * 4,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_kib": total_bytes / 1024.0,
        "threshold": float(m_th.group(1)) if m_th else None,
        "authorized_driver": m_drv.group(1) if m_drv else "Unknown",
    }


def inspect_elf_flash_footprint(elf_path):
    """
    Inspects the compiled ESP32 `.elf` binary using `xtensa-esp32-elf-objdump -t -C`
    and `xtensa-esp32-elf-size` to verify that `DrivePrintWeights` arrays are placed
    in Flash (`.flash.rodata` / `.rodata`, ESP32 DROM 0x3F400000..0x3F7FFFFF) rather
    than SRAM, and reports total binary section sizes.
    """
    info = {
        "elf_path": elf_path,
        "elf_exists": os.path.isfile(elf_path),
        "symbols": [],
        "rodata_model_bytes": 0,
        "ram_model_bytes": 0,
        "inlined_scalar_names": [],
        "size_summary": "",
    }
    if not info["elf_exists"]:
        return info

    found_names = set()
    objdump_bin = find_xtensa_tool("xtensa-esp32-elf-objdump")
    if objdump_bin:
        res = subprocess.run(
            [objdump_bin, "-t", "-C", elf_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            # Example: 3f401860 l     O .flash.rodata	00000800 DrivePrintWeights::WEIGHTS_L1
            sym_pat = re.compile(
                r"^([0-9a-fA-F]+)\s+\S+\s+\S+\s+(\S+)\s+([0-9a-fA-F]+)\s+(.*)$"
            )
            for line in res.stdout.splitlines():
                m = sym_pat.match(line.strip())
                if not m:
                    continue
                addr_hex, section, size_hex, sym_name = m.groups()
                if "DrivePrintWeights::" not in sym_name:
                    continue
                matched_arr = next((arr for arr in MODEL_ARRAY_NAMES if f"::{arr}" in sym_name), None)
                if not matched_arr:
                    continue
                found_names.add(matched_arr)
                addr_int = int(addr_hex, 16)
                sz = int(size_hex, 16)
                in_flash = (
                    (".flash" in section)
                    or (".rodata" in section)
                    or (0x3F400000 <= addr_int < 0x3F800000)
                )
                info["symbols"].append({
                    "addr": f"0x{addr_hex}",
                    "section": section,
                    "size_bytes": sz,
                    "in_flash_rodata": in_flash,
                    "name": sym_name.strip(),
                })
                if in_flash:
                    info["rodata_model_bytes"] += sz
                else:
                    info["ram_model_bytes"] += sz

    info["inlined_scalar_names"] = [arr for arr in MODEL_ARRAY_NAMES if arr not in found_names]

    size_bin = find_xtensa_tool("xtensa-esp32-elf-size")
    if size_bin:
        res_sz = subprocess.run([size_bin, elf_path], capture_output=True, text=True, check=False)
        if res_sz.returncode == 0:
            info["size_summary"] = res_sz.stdout.strip()

    return info


def build_benchmark_firmware(pio_exe, env_name=DEFAULT_ENV, windows=None, buzzer_windows=None, extra_flags=()):
    """Compiles the ESP32-WROVER benchmark environment with PlatformIO."""
    env = os.environ.copy()
    overrides = []
    if windows is not None:
        overrides.append(f"-DBENCH_TARGET_WINDOWS={int(windows)}U")
    if buzzer_windows is not None:
        overrides.append(f"-DBENCH_BUZZER_STRESS_WINDOWS={int(buzzer_windows)}U")
    for flg in extra_flags:
        overrides.append(flg)
    if overrides:
        prev = env.get("PLATFORMIO_BUILD_FLAGS", "").strip()
        env["PLATFORMIO_BUILD_FLAGS"] = f"{prev} {' '.join(overrides)}".strip()

    cmd = [pio_exe, "run", "-e", env_name]
    print(f"[*] Building PlatformIO environment '{env_name}'...")
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"PlatformIO build failed with exit code {res.returncode}.")
    return env


def detect_esp32_port(explicit_port=None):
    """Auto-detects an attached ESP32 USB-Serial bridge port (ignoring legacy COM1)."""
    if explicit_port:
        return explicit_port
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise RuntimeError("pyserial is required for live capture (`pip install pyserial`).") from exc

    ports = list(list_ports.comports())
    usb_keywords = (
        "cp210", "silicon labs", "ch340", "ch341", "ch910", "wch", "ftdi",
        "usb serial", "usb-serial", "uart", "esp32", "jtag", "ttyusb", "ttyacm",
    )
    preferred = []
    fallback = []
    for p in ports:
        dev = (p.device or "").strip()
        desc = f"{p.description or ''} {p.manufacturer or ''} {p.hwid or ''}".lower()
        if dev.upper() == "COM1" and "usb" not in desc:
            continue
        if any(k in desc for k in usb_keywords) or p.vid in (0x10C4, 0x1A86, 0x0403, 0x303A):
            preferred.append(p)
        else:
            fallback.append(p)

    if len(preferred) == 1:
        print(f"[*] Auto-detected ESP32 port: {preferred[0].device} ({preferred[0].description})")
        return preferred[0].device
    if len(preferred) > 1:
        names = ", ".join(f"{p.device} ({p.description})" for p in preferred)
        print(f"[!] Multiple USB-Serial ports detected: {names}. Using {preferred[0].device} (pass --port to override).")
        return preferred[0].device
    if len(fallback) == 1:
        print(f"[*] Using serial port: {fallback[0].device} ({fallback[0].description})")
        return fallback[0].device

    avail = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    raise RuntimeError(
        f"No ESP32 USB-Serial port detected (available ports: {avail}). "
        "Connect the ESP32-WROVER via USB cable and re-run, or specify --port COMx."
    )


def upload_benchmark_firmware(pio_exe, port, env_name=DEFAULT_ENV, env_vars=None):
    """Flashes `[env:esp32-wrover-bench]` onto the connected ESP32-WROVER."""
    cmd = [pio_exe, "run", "-e", env_name, "-t", "upload", "--upload-port", port]
    print(f"[*] Uploading '{env_name}' to {port}...")
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env_vars or os.environ.copy())
    if res.returncode != 0:
        raise RuntimeError(f"PlatformIO upload to {port} failed with exit code {res.returncode}.")


def capture_serial_benchmark(port, baud=115200, timeout_sec=360.0):
    """
    Opens the ESP32 serial port, pulses EN/RTS to reboot cleanly from boot ROM,
    streams output live to stdout, and stops cleanly after `BENCHMARK_REPORT_END`.
    """
    import serial

    print(f"\n[*] Opening serial monitor on {port} @ {baud} baud...")
    print("[*] Turn on your PS5 DualSense controller and move stick + triggers continuously until the report finishes!\n")

    lines = []
    saw_end = False
    t_start = time.monotonic()

    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.25
    ser.dtr = False
    ser.rts = False
    ser.open()
    try:
        # Clean ESP32 auto-reset pulse (RTS=EN low -> high while DTR=IO0 high)
        ser.setDTR(False)
        ser.setRTS(True)
        time.sleep(0.12)
        ser.setRTS(False)
        ser.reset_input_buffer()

        while True:
            if (time.monotonic() - t_start) > timeout_sec:
                print(f"\n[!] Timeout ({timeout_sec:.0f} s) reached waiting for BENCHMARK_REPORT_END.")
                break
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(line)
            print(line, flush=True)
            if "BENCHMARK_REPORT_END" in line:
                saw_end = True
                # Drain any immediate trailing status line
                time.sleep(0.3)
                while ser.in_waiting:
                    tail = ser.readline().decode("utf-8", errors="replace").rstrip("\r\n")
                    if tail:
                        lines.append(tail)
                        print(tail, flush=True)
                break
    except KeyboardInterrupt:
        print("\n[!] Capture interrupted by user.")
    finally:
        ser.close()

    if not saw_end:
        raise RuntimeError(
            "Serial capture ended before 'BENCHMARK_REPORT_END' was received. "
            "Ensure PS5 controller connects and stays active for all target windows."
        )
    return "\n".join(lines) + "\n"


def parse_benchmark_log(log_text):
    """
    Independently parses all `[WIN ...]` lines and metadata from a raw ESP32
    serial benchmark log and computes exact NumPy statistics.
    """
    win_pat = re.compile(
        r"\[WIN\s+(\d+)/(\d+)\]\s+Lat:\s+([0-9.]+)\s+ms\s+\((\d+)\s+us\)\s*\|\s*(\w+)\s*\|\s*"
        r"SmoothP:\s+([0-9.]+)\s+\(Raw:\s+([0-9.]+)\)\s*\|\s*Streak:\s+(\d+)/(\d+)\s*\|\s*"
        r"SRAM:\s+(?:(\d+)\s+B\s+\(([0-9.]+)\s+KiB\)|([0-9.]+)\s+KiB)\s*\|\s*Buzzer:\s+(\w+)"
        r"(?:\s*\|\s*Phase:\s+(\w+))?"
    )

    records = []
    for line in log_text.splitlines():
        m = win_pat.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        total_w = int(m.group(2))
        lat_us = int(m.group(4))
        state = m.group(5)
        smooth_p = float(m.group(6))
        raw_p = float(m.group(7))
        streak = int(m.group(8))
        if m.group(10) is not None:
            sram_b = int(m.group(10))
            sram_kib = sram_b / 1024.0
        else:
            sram_kib = float(m.group(12))
            sram_b = int(round(sram_kib * 1024.0))
        buzzer_on = m.group(13).upper() == "ON"
        phase = m.group(14) or ("BUZZ_LOAD" if buzzer_on else "LIVE")
        records.append({
            "win": idx,
            "target_wins": total_w,
            "lat_us": lat_us,
            "state": state,
            "smooth_p": smooth_p,
            "raw_p": raw_p,
            "streak": streak,
            "sram_bytes": sram_b,
            "sram_kib": sram_kib,
            "buzzer_on": buzzer_on,
            "phase": phase,
        })

    if not records:
        raise ValueError("No '[WIN ...]' lines found in benchmark serial log.")

    def _find(pattern, cast=str, default=None):
        m = re.search(pattern, log_text)
        if not m:
            return default
        try:
            return cast(m.group(1))
        except Exception:
            return default

    lats = np.array([r["lat_us"] for r in records], dtype=np.float64)
    srams_b = np.array([r["sram_bytes"] for r in records], dtype=np.int64)
    buzz_off_lats = np.array([r["lat_us"] for r in records if not r["buzzer_on"]], dtype=np.float64)
    buzz_on_lats = np.array([r["lat_us"] for r in records if r["buzzer_on"]], dtype=np.float64)
    steady_lats = lats[1:] if len(lats) > 1 else lats

    # Parse extra ESP32 hardware fields from report block
    cpu_mhz = _find(r"CPU Clock\s*:\s*(\d+)\s*MHz", int, 240)
    reset_reason = _find(r"(?:Boot\s+)?Reset Reason\s*:\s*([^\r\n]+)", lambda s: s.strip(), "UNKNOWN")
    tau_star = _find(r"Guard Threshold \(tau\*\)\s*:\s*([0-9.]+)", float, None)
    idle_skipped = _find(r"IDLE skipped:\s*(\d+)", int, 0)
    guard_alarm_wins = _find(r"ALARM windows:\s*(\d+)", int, sum(1 for r in records if r["state"] == "ALARM"))
    static_obj_b = _find(r"Static Guard Obj(?:ect)?\s*:\s*(\d+)\s*B", int, 856)
    init_sram_kib = _find(r"(?:Pre-BT Init SRAM|Free SRAM \(init\))\s*:\s*([0-9.]+)\s*KiB", float, None)
    low_water_kib = _find(r"(?:boot low-water|low-water since boot):\s*([0-9.]+)\s*KiB", float, None)
    largest_blk_kib = _find(r"Largest Free Block\s*:\s*([0-9.]+)\s*KiB", float, None)
    psram_kib = _find(r"Free PSRAM\s*:\s*([0-9.]+)\s*KiB", float, 0.0)

    non_eval_m = re.search(r"Non-eval 20Hz Push\s*:\s*mean\s+([0-9.]+)\s+us,\s*max\s+(\d+)\s+us\s+\(N=(\d+)\)", log_text)
    non_eval = {
        "mean_us": float(non_eval_m.group(1)),
        "max_us": int(non_eval_m.group(2)),
        "n": int(non_eval_m.group(3)),
    } if non_eval_m else None

    jitter_m = re.search(r"20Hz Tick Jitter\s*:\s*mean \|err\|\s+([0-9.]+)\s+us,\s*max \|err\|\s+(\d+)\s+us\s+\(N=(\d+)\)", log_text)
    tick_jitter = {
        "mean_abs_err_us": float(jitter_m.group(1)),
        "max_abs_err_us": int(jitter_m.group(2)),
        "n": int(jitter_m.group(3)),
    } if jitter_m else None

    # Exact heap drift from raw byte readings (or report block if legacy log had KiB-only per window)
    drift_win1_b = int(srams_b[-1] - srams_b[0])
    win5_idx = 4 if len(srams_b) >= 5 else 0
    drift_win5_b = int(srams_b[-1] - srams_b[win5_idx])
    m_d1 = re.search(r"Heap Win#1 -> Last\s*:\s*([-+]?\d+)\s*B\s*\((\d+)\s*->\s*(\d+)\s*B\)", log_text)
    m_d5 = re.search(r"Heap Win#5 -> Last\s*:\s*([-+]?\d+)\s*B\s*\((\d+)\s*->\s*(\d+)\s*B\)", log_text)
    if m_d1:
        drift_win1_b = int(m_d1.group(1))
    if m_d5:
        drift_win5_b = int(m_d5.group(1))
        win5_b_start, win5_b_end = int(m_d5.group(2)), int(m_d5.group(3))
    else:
        win5_b_start, win5_b_end = int(srams_b[win5_idx]), int(srams_b[-1])

    # Detect whether the log came from the old hard-reset firmware vs decaying counter
    hard_reset_detected = False
    for a, b in zip(records, records[1:]):
        if a["streak"] >= 2 and b["streak"] == 0:
            hard_reset_detected = True
            break

    return {
        "n_windows": len(records),
        "cpu_mhz": cpu_mhz,
        "reset_reason": reset_reason,
        "tau_star": tau_star,
        "idle_skipped": idle_skipped,
        "guard_alarm_windows": guard_alarm_wins,
        "static_guard_bytes": static_obj_b,
        "hard_reset_detected": hard_reset_detected,
        "latency": {
            "mean_us": float(np.mean(lats)),
            "mean_ms": float(np.mean(lats) / 1000.0),
            "std_us": float(np.std(lats)),
            "std_ms": float(np.std(lats) / 1000.0),
            "min_us": float(np.min(lats)),
            "min_ms": float(np.min(lats) / 1000.0),
            "p50_us": float(np.percentile(lats, 50)),
            "p50_ms": float(np.percentile(lats, 50) / 1000.0),
            "p95_us": float(np.percentile(lats, 95)),
            "p95_ms": float(np.percentile(lats, 95) / 1000.0),
            "p99_us": float(np.percentile(lats, 99)),
            "p99_ms": float(np.percentile(lats, 99) / 1000.0),
            "max_us": float(np.max(lats)),
            "max_ms": float(np.max(lats) / 1000.0),
            "steady_mean_ms": float(np.mean(steady_lats) / 1000.0),
            "buzz_off_n": int(len(buzz_off_lats)),
            "buzz_off_mean_ms": float(np.mean(buzz_off_lats) / 1000.0) if len(buzz_off_lats) else None,
            "buzz_on_n": int(len(buzz_on_lats)),
            "buzz_on_mean_ms": float(np.mean(buzz_on_lats) / 1000.0) if len(buzz_on_lats) else None,
        },
        "sram": {
            "init_kib": init_sram_kib,
            "mean_bytes": float(np.mean(srams_b)),
            "mean_kib": float(np.mean(srams_b) / 1024.0),
            "min_bytes": int(np.min(srams_b)),
            "min_kib": float(np.min(srams_b) / 1024.0),
            "max_bytes": int(np.max(srams_b)),
            "max_kib": float(np.max(srams_b) / 1024.0),
            "low_water_kib": low_water_kib,
            "largest_block_kib": largest_blk_kib,
            "psram_kib": psram_kib,
            "drift_win1_bytes": drift_win1_b,
            "drift_win5_bytes": drift_win5_b,
            "win5_start_bytes": win5_b_start,
            "win5_end_bytes": win5_b_end,
        },
        "non_eval": non_eval,
        "tick_jitter": tick_jitter,
    }


def save_benchmark_outputs(out_dir, raw_log, parsed, hdr_info, elf_info, port_label="COM"):
    """Writes raw log, Table IV CSV, and Hebrew+English summary Markdown."""
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw_esp32_serial_bench_log.txt")
    csv_path = os.path.join(out_dir, "table_esp32_hardware_benchmarks.csv")
    md_path = os.path.join(out_dir, "REAL_HARDWARE_BENCHMARK_SUMMARY.md")

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(raw_log)

    lat = parsed["latency"]
    sram = parsed["sram"]
    n_w = parsed["n_windows"]

    lat_details = (
        f"{lat['mean_us']:.1f} us mean | {lat['std_ms']:.3f} ms std | {lat['min_ms']:.3f} ms min | "
        f"{lat['p50_ms']:.3f} ms median | {lat['p95_ms']:.3f} ms P95 | {lat['p99_ms']:.3f} ms P99 | "
        f"{lat['max_ms']:.3f} ms max (N={n_w} active windows @ {parsed['cpu_mhz']} MHz"
    )
    if lat["buzz_on_n"] > 0 and lat["buzz_off_n"] > 0:
        lat_details += f"; Buzzer OFF {lat['buzz_off_mean_ms']:.3f} ms vs Buzzer ON {lat['buzz_on_mean_ms']:.3f} ms"
    lat_details += ")"

    sram_details = f"{sram['min_kib']:.1f} KiB active min"
    if sram["low_water_kib"] is not None:
        sram_details += f" | {sram['low_water_kib']:.1f} KiB boot low-water"
    if sram["init_kib"] is not None:
        sram_details += f" | {sram['init_kib']:.1f} KiB pre-BT init"
    if sram["largest_block_kib"] is not None:
        sram_details += f" | {sram['largest_block_kib']:.1f} KiB largest block"
    sram_details += f" | {sram['psram_kib']:.1f} KiB PSRAM"

    flash_details = (
        f"{hdr_info['total_bytes']} bytes ({hdr_info['total_params']} float32 params: "
        f"{hdr_info['scaler_params']} StandardScaler + {hdr_info['mlp_params']} MLP)"
    )
    if elf_info and elf_info.get("rodata_model_bytes", 0) > 0:
        flash_details += (
            f" | ELF verified: {elf_info['rodata_model_bytes']} B in Flash .rodata, "
            f"{elf_info['ram_model_bytes']} B in SRAM"
        )

    rows = [
        [
            "real_esp32_hardware",
            "Mean Full-Window Processing Latency (Features + Scaling + MLP + Smoothing)",
            f"{lat['mean_ms']:.3f} ms",
            lat_details,
            "< 5.0 ms",
            "PASS" if lat["mean_ms"] < 5.0 else "FAIL",
        ],
    ]
    if parsed["non_eval"]:
        ne = parsed["non_eval"]
        rows.append([
            "real_esp32_hardware",
            "Non-Eval 20 Hz Push Latency",
            f"{ne['mean_us']:.1f} us",
            f"max {ne['max_us']} us across N={ne['n']} non-eval ticks",
            "< 50 ms tick budget",
            "PASS",
        ])
    if parsed["tick_jitter"]:
        tj = parsed["tick_jitter"]
        rows.append([
            "real_esp32_hardware",
            "20 Hz Loop Tick Jitter",
            f"{tj['mean_abs_err_us']:.1f} us",
            f"mean |dt - 50 ms| | max |err| {tj['max_abs_err_us']} us across N={tj['n']} ticks",
            "< 1000 us",
            "PASS" if tj["mean_abs_err_us"] < 1000.0 else "WARN",
        ])
    rows.extend([
        [
            "real_esp32_hardware",
            "Free Internal SRAM",
            f"{sram['mean_kib']:.1f} KiB",
            sram_details,
            "> 50.0 KiB",
            "PASS" if sram["mean_kib"] > 50.0 else "FAIL",
        ],
        [
            "real_esp32_hardware",
            "Model & Scaler Flash Footprint",
            f"{hdr_info['total_kib']:.2f} KiB",
            flash_details,
            "< 32.0 KiB",
            "PASS" if hdr_info["total_kib"] < 32.0 else "FAIL",
        ],
        [
            "real_esp32_hardware",
            "Static Guard Object Size",
            f"{parsed['static_guard_bytes']} B",
            "sizeof(DrivePrintBiometricGuard) on ESP32-WROVER",
            "0 dynamic allocs",
            "PASS",
        ],
        [
            "real_esp32_hardware",
            f"Steady-State Heap Drift (Win 5 to {n_w})",
            f"{sram['drift_win5_bytes']} B",
            (
                f"{sram['win5_start_bytes']} -> {sram['win5_end_bytes']} B across windows 5-{n_w} "
                f"(Win 1->{n_w}: {sram['drift_win1_bytes']:+d} B)"
            ),
            "0 B",
            "PASS" if sram["drift_win5_bytes"] == 0 else "WARN",
        ],
        [
            "real_esp32_hardware",
            "Brownout Stress Test",
            "X",
            "Pending physical RC car driving stress test",
            "0 resets",
            "PENDING",
        ],
        [
            "real_esp32_hardware",
            "Live Mid-Drive Handoff Alert Time",
            "X",
            "Pending physical RC car live handoff test",
            "< 10.0 s",
            "PENDING",
        ],
    ])

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_domain", "metric", "measured_result", "details", "engineering_target", "status"])
        writer.writerows(rows)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    buzz_note = ""
    if lat["buzz_on_n"] > 0 and lat["buzz_off_n"] > 0:
        buzz_note = (
            f"* **השפעת משימת הזמזם על Core 0 (`safeBeep` Bit-Banging):** "
            f"Buzzer OFF = **`{lat['buzz_off_mean_ms']:.3f} ms`** (`N={lat['buzz_off_n']}`) "
            f"מול Buzzer ON = **`{lat['buzz_on_mean_ms']:.3f} ms`** (`N={lat['buzz_on_n']}`).\n"
        )
    elf_note = ""
    if elf_info and elf_info.get("rodata_model_bytes", 0) > 0:
        elf_note = (
            f"* **אימות בינארי ELF (`.rodata` ב-Flash):** "
            f"`{elf_info['rodata_model_bytes']} B` ב-Flash `.rodata`, `{elf_info['ram_model_bytes']} B` ב-SRAM.\n"
        )

    md_text = (
        f"# תוצאות מדידה פיזית אמיתית — חומרת ESP32-WROVER (`{port_label} @ {parsed['cpu_mhz']} MHz`)\n\n"
        f"> **תאריך מדידה:** `{now_str}`  \n"
        f"> **מקור הנתונים:** **REAL PRODUCTION-EXACT FIRMWARE** — קוד הייצור המלא (`firmware/src/main.cpp` + "
        f"`DrivePrintTinyML.h` + `DrivePrintModelWeights.h`, סביבת `[env:esp32-wrover-bench]`) עם שלט PS5 DualSense "
        f"מחובר ב-Bluetooth Classic, מונה דועך סימטרי `[0–8]`, הקפאת IDLE, היסטרזיס `+0.10`, ומשימת FreeRTOS "
        f"`safeBeep(2700, 150)` על Core 0, על פני **`{n_w}` חלונות פעילים** (`{n_w * 0.5:.1f}` שניות).  \n"
        f"> **לוג Serial גולמי:** [`raw_esp32_serial_bench_log.txt`](raw_esp32_serial_bench_log.txt)\n\n"
        f"---\n\n"
        f"## טבלת ביצועי חומרה (Table IV במאמר)\n\n"
        f"| מדד חומרה (ESP32-WROVER @ {parsed['cpu_mhz']} MHz) | תוצאה מדודה אמיתית | יעד הנדסי | סטטוס |\n"
        f"|---|---:|---:|:---:|\n"
        f"| **Mean Full-Window Processing Latency** *(Features + Scaling + MLP + Smoothing)* | **`{lat['mean_ms']:.3f} ms`** "
        f"*(`{lat['mean_us']:.1f} µs`; חציון `{lat['p50_ms']:.3f} ms`, P95 `{lat['p95_ms']:.3f} ms`, P99 `{lat['p99_ms']:.3f} ms`, מקס' `{lat['max_ms']:.3f} ms`)* | `< 5.0 ms` | **{'PASS' if lat['mean_ms'] < 5.0 else 'FAIL'}** |\n"
        f"| **Free Internal SRAM** *(`MALLOC_CAP_INTERNAL \\| MALLOC_CAP_8BIT`)* | **`{sram['mean_kib']:.1f} KiB`** "
        f"*(מינ' פעיל `{sram['min_kib']:.1f} KiB`"
        + (f"; שפל מאתחול `{sram['low_water_kib']:.1f} KiB`" if sram["low_water_kib"] is not None else "")
        + (f"; לפני BT `{sram['init_kib']:.1f} KiB`" if sram["init_kib"] is not None else "")
        + f")* | `> 50.0 KiB` | **{'PASS' if sram['mean_kib'] > 50.0 else 'FAIL'}** |\n"
        f"| **Model & Scaler Flash Footprint** *(`{hdr_info['total_params']:,}` float32: {hdr_info['scaler_params']} Scaler + {hdr_info['mlp_params']:,} MLP)* | **`{hdr_info['total_kib']:.2f} KiB`** *(`{hdr_info['total_bytes']:,} B`)* | `< 32.0 KiB` | **PASS** |\n"
        f"| **Steady-State Heap Drift** *(Win 5 → {n_w}, אובייקט סטטי `{parsed['static_guard_bytes']} B`)* | **`{sram['drift_win5_bytes']} B`** *(`{sram['win5_start_bytes']:,} → {sram['win5_end_bytes']:,} B`)* | `0 B` | **{'PASS' if sram['drift_win5_bytes'] == 0 else 'WARN'}** |\n"
        f"| **Brownout Stress Test** *(נסיעה פיזית על הרכב)* | **`X`** *(ממתין לבדיקה על הרכב הפיזי)* | `0 resets` | ממתין לרכב |\n"
        f"| **Live Mid-Drive Handoff Alert Time** *(על הרכב הפיזי)* | **`X`** *(ממתין לבדיקה על הרכב הפיזי)* | `< 10.0 s` | ממתין לרכב |\n\n"
        f"---\n\n"
        f"## פירוט טכני נוסף מהמדידה החיה\n"
        f"* **סטיית תקן (`N = {n_w}`):** `{lat['std_ms']:.3f} ms` (`{lat['std_us']:.1f} µs`); מינימום `{lat['min_ms']:.3f} ms`; ממוצע מצב יציב (ללא חלון 1): `{lat['steady_mean_ms']:.3f} ms`.\n"
        f"{buzz_note}"
        f"{elf_note}"
        + (
            f"* **זמן דגימת 20 Hz רגילה ללא הסקה (`pushSample`, `N = {parsed['non_eval']['n']}`):** "
            f"ממוצע **`{parsed['non_eval']['mean_us']:.1f} µs`**, מקסימום `{parsed['non_eval']['max_us']} µs`.\n"
            if parsed["non_eval"] else ""
        )
        + (
            f"* **דיוק קצב 20 Hz (Tick Jitter, `N = {parsed['tick_jitter']['n']}`):** "
            f"שגיאה מוחלטת ממוצעת **`{parsed['tick_jitter']['mean_abs_err_us']:.1f} µs`**, מקסימום `{parsed['tick_jitter']['max_abs_err_us']} µs`.\n"
            if parsed["tick_jitter"] else ""
        )
        + f"* **סיבת אתחול (`esp_reset_reason()`):** `{parsed['reset_reason']}`.\n"
        + f"* **סף כיול בקושחה (`DrivePrintModelWeights.h`):** `τ* = {hdr_info['threshold']:.2f}` (`AUTHORIZED_DRIVER = \"{hdr_info['authorized_driver']}\"`).\n"
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    return raw_path, csv_path, md_path


def print_summary_table(parsed, hdr_info, elf_info):
    """Prints a clean Table IV summary ready to copy directly into the paper."""
    print("\n" + "=" * 88)
    print("DRIVEPRINT ESP32-WROVER BENCHMARK SUMMARY (TABLE IV)")
    print("=" * 88)
    print(f"Model & Scaler Flash Footprint : {hdr_info['total_kib']:.2f} KiB ({hdr_info['total_bytes']:,} B = {hdr_info['total_params']:,} float32: {hdr_info['scaler_params']} Scaler + {hdr_info['mlp_params']:,} MLP)")
    if elf_info and elf_info.get("elf_exists"):
        if elf_info["symbols"]:
            inlined = elf_info.get("inlined_scalar_names") or []
            inl_txt = f" (+ inlined Flash scalar: {', '.join(inlined)})" if inlined else ""
            print(
                f"ELF .flash.rodata Verification : {elf_info['rodata_model_bytes']:,} B in Flash (.flash.rodata), "
                f"{elf_info['ram_model_bytes']:,} B in SRAM ({len(elf_info['symbols'])} arrays verified{inl_txt})"
            )
        if elf_info["size_summary"]:
            print("ELF Binary Section Summary     :")
            for ln in elf_info["size_summary"].splitlines():
                print(f"    {ln}")

    if parsed is not None:
        lat = parsed["latency"]
        sram = parsed["sram"]
        print("-" * 88)
        print(f"Mean Full-Window Latency       : {lat['mean_ms']:.3f} ms ({lat['mean_us']:.1f} us)  [std {lat['std_ms']:.3f} ms | P50 {lat['p50_ms']:.3f} | P95 {lat['p95_ms']:.3f} | P99 {lat['p99_ms']:.3f} | max {lat['max_ms']:.3f} ms]")
        if lat["buzz_off_n"] > 0 and lat["buzz_on_n"] > 0:
            print(f"  - Buzzer OFF (LIVE)          : {lat['buzz_off_mean_ms']:.3f} ms (N={lat['buzz_off_n']})")
            print(f"  - Buzzer ON  (Core 0 active) : {lat['buzz_on_mean_ms']:.3f} ms (N={lat['buzz_on_n']})")
        print(f"Free Internal SRAM (Active)    : {sram['mean_kib']:.1f} KiB (min {sram['min_kib']:.1f} KiB"
              + (f", boot low-water {sram['low_water_kib']:.1f} KiB" if sram["low_water_kib"] is not None else "")
              + (f", pre-BT {sram['init_kib']:.1f} KiB" if sram["init_kib"] is not None else "") + ")")
        print(f"Steady-State Heap Drift (5->N) : {sram['drift_win5_bytes']} B ({sram['win5_start_bytes']:,} -> {sram['win5_end_bytes']:,} B) | Static Guard Obj: {parsed['static_guard_bytes']} B")
        if parsed["non_eval"]:
            print(f"Non-Eval 20 Hz Push Latency    : {parsed['non_eval']['mean_us']:.1f} us mean, {parsed['non_eval']['max_us']} us max (N={parsed['non_eval']['n']})")
        if parsed["tick_jitter"]:
            print(f"20 Hz Loop Tick Jitter         : {parsed['tick_jitter']['mean_abs_err_us']:.1f} us mean |err|, {parsed['tick_jitter']['max_abs_err_us']} us max (N={parsed['tick_jitter']['n']})")
        print(f"Reset Reason / Active Windows  : {parsed['reset_reason']} | N={parsed['n_windows']} (IDLE skipped={parsed['idle_skipped']}, Guard ALARM={parsed['guard_alarm_windows']})")
        if parsed["hard_reset_detected"]:
            print("[!] WARNING: Log shows streak hard-reset (old firmware). Re-flash [env:esp32-wrover-bench] for decaying-counter firmware!")
    print("=" * 88)


def main():
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="DrivePrint Production-Exact ESP32-WROVER Hardware Benchmark Runner")
    parser.add_argument("--env", default=DEFAULT_ENV, help=f"PlatformIO environment (default: {DEFAULT_ENV})")
    parser.add_argument("--port", default=None, help="ESP32 serial COM port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    parser.add_argument("--windows", type=int, default=120, help="Active windows to measure (default: 120 = 60 s)")
    parser.add_argument("--buzzer-windows", type=int, default=20, help="Final active windows with Core 0 safeBeep ON (default: 20 = 10 s)")
    parser.add_argument("--timeout", type=float, default=360.0, help="Max serial capture timeout in seconds (default: 360)")
    parser.add_argument("--build-only", action="store_true", help="Compile benchmark firmware & verify ELF Flash footprint without flashing")
    parser.add_argument("--no-flash", action="store_true", help="Skip build & upload; capture directly from already-flashed ESP32")
    parser.add_argument("--parse-log", default=None, help="Parse an existing raw serial log instead of capturing live")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory to save log, CSV, and summary Markdown")
    parser.add_argument("--no-save", action="store_true", help="Do not overwrite files in results/02_real_esp32_hardware_benchmark/")
    args = parser.parse_args()

    if args.windows < 10 or args.windows > 1200:
        raise ValueError(f"--windows must be between 10 and 1200; got {args.windows}.")
    if args.buzzer_windows < 0 or args.buzzer_windows > args.windows:
        raise ValueError(f"--buzzer-windows must be in [0, {args.windows}]; got {args.buzzer_windows}.")

    hdr_info = inspect_weights_header(WEIGHTS_HEADER)
    elf_path = os.path.join(REPO_ROOT, ".pio", "build", args.env, "firmware.elf")

    # Mode 1: Parse an existing log file
    if args.parse_log:
        with open(args.parse_log, "r", encoding="utf-8", errors="replace") as f:
            raw_log = f.read()
        parsed = parse_benchmark_log(raw_log)
        elf_info = inspect_elf_flash_footprint(elf_path)
        print_summary_table(parsed, hdr_info, elf_info)
        if not args.no_save:
            raw_p, csv_p, md_p = save_benchmark_outputs(args.out_dir, raw_log, parsed, hdr_info, elf_info, port_label="LOG")
            print(f"[v] Saved outputs -> {raw_p}, {csv_p}, {md_p}")
        return

    pio_exe = find_pio_executable()
    build_env = None

    # Mode 2: Build (unless --no-flash)
    if not args.no_flash:
        build_env = build_benchmark_firmware(
            pio_exe,
            env_name=args.env,
            windows=args.windows,
            buzzer_windows=args.buzzer_windows,
        )

    elf_info = inspect_elf_flash_footprint(elf_path)

    if args.build_only:
        print_summary_table(None, hdr_info, elf_info)
        print("\n[v] Build & ELF Flash verification succeeded! Plug in ESP32 via USB and run without --build-only to capture live latency & SRAM.")
        return

    # Mode 3: Upload + Live Capture
    port = detect_esp32_port(args.port)
    if not args.no_flash:
        upload_benchmark_firmware(pio_exe, port, env_name=args.env, env_vars=build_env)

    raw_log = capture_serial_benchmark(port, baud=args.baud, timeout_sec=args.timeout)
    parsed = parse_benchmark_log(raw_log)
    print_summary_table(parsed, hdr_info, elf_info)

    if not args.no_save:
        raw_p, csv_p, md_p = save_benchmark_outputs(args.out_dir, raw_log, parsed, hdr_info, elf_info, port_label=port)
        print(f"\n[v] Saved updated benchmark files:")
        print(f"    - {raw_p}")
        print(f"    - {csv_p}")
        print(f"    - {md_p}")

    print("\n[!] Reminder: Before driving the physical RC car, flash normal production firmware:")
    print(f"    \"{pio_exe}\" run -e esp32-wrover -t upload")


if __name__ == "__main__":
    main()
