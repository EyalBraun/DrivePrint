"""
DrivePrint — Physical ESP32 RC Vehicle Model Trainer (firmware/train_esp32_model.py)

Dedicated training entrypoint for physical RC vehicle MicroSD telemetry stored inside
'firmware/Data/' (kept completely isolated from Forza simulation logs in 'sim/Data/').

Workflow:
  1. Copy the contents of '/Data' from the ESP32 MicroSD card into 'firmware/Data/'.
  2. Run `python firmware/train_esp32_model.py`.
  3. Set `#define DATA_COLLECTION_MODE false` in 'firmware/include/Config.h' and flash ESP32.
"""

import os
import sys

FIRMWARE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(FIRMWARE_DIR)
SIM_DIR = os.path.join(REPO_ROOT, "sim")

if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import train_model  # noqa: E402


def main():
    firmware_data_dir = os.path.join(FIRMWARE_DIR, "Data")
    print("[*] Training Physical RC Vehicle TinyML Model from MicroSD Card Data:")
    print(f"    Source Folder : {firmware_data_dir}")

    try:
        train_model.main(
            data_root=firmware_data_dir,
            output_dir=FIRMWARE_DIR,
            prefix="esp32",
            model_filename="driveprint_esp32_model.pkl",
            export_to_esp32=True,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[!] Dataset not ready: {exc}")
        print("    Copy your recorded CSV files from the MicroSD '/Data' folder into:")
        print(f"      - {os.path.join(firmware_data_dir, 'Training Data')}")
        print(f"      - {os.path.join(firmware_data_dir, 'eval Data', 'Authorized_D_data')}")
        print(f"      - {os.path.join(firmware_data_dir, 'eval Data', 'Closed Set')}")
        print(f"      - {os.path.join(firmware_data_dir, 'eval Data', 'Open Set')} (optional)")
        sys.exit(1)


if __name__ == "__main__":
    main()
