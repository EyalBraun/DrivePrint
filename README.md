# DrivePrint: Real-Time Continuous Driver Authentication via Behavioral Biometrics

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Compact%20Neural%20Network-brightgreen.svg)](https://scikit-learn.org/)
[![Embedded TinyML](https://img.shields.io/badge/ESP32-Real--Time%20TinyML%20C%2B%2B17-purple.svg)](#-repository-structure)
[![Telemetry](https://img.shields.io/badge/Telemetry-20Hz%20Real--Time-orange.svg)](#-quick-start)
[![Recognition](https://img.shields.io/badge/Award-Top%20100%20National%20Young%20Scientists%20%26%20Developers-gold.svg)](#driveprint-real-time-continuous-driver-authentication-via-behavioral-biometrics)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An independent end-to-end machine learning and embedded TinyML system investigating whether high-frequency driving control telemetry can continuously identify and authenticate drivers in real time **without memorizing track geometry**.

> 🏆 **Recognition:** Built entirely independently without lab resources or mentorship; selected among the **Top 100 projects nationwide (ages 15–20)** at the **Israeli National Young Scientists & Developers Competition**.

---

## 🎯 Problem Statement & Motivation

Traditional automotive security systems rely on **static, one-time authentication at startup** (physical keys, RF fobs, or immobilizers). Once a vehicle is in motion, static mechanisms cannot detect relay attacks, credential cloning, or mid-session unauthorized driver handoffs.

**DrivePrint** introduces a continuous, zero-trust biometric layer based exclusively on **neuromotor driving dynamics**—authenticating the driver every 0.5 seconds by analyzing subconscious micro-corrections in steering, pedal modulation, and transition kinetics across both a high-fidelity simulation testbed and a physical ESP32-WROVER vehicle platform.

---

## 📂 Repository Structure

```text
DrivePrint/
├── sim/                             # Simulation & ML Validation Pipeline (Forza 20 Hz UDP)
│   ├── forza_logger.py              # Phase-locked 20 Hz Forza UDP telemetry recorder
│   ├── train_model.py               # Purged temporal-block CV, Closed/Open Set evaluation & ROC/EER
│   ├── live_guard.py                # Real-time biometric guard (Forza UDP + HUD + Handover Demo)
│   └── export_esp32_model.py        # Exports trained MLP + StandardScaler to C++17 Flash header
├── firmware/                        # Physical ESP32-WROVER Cyber-Physical Vehicle Platform
│   ├── include/
│   │   ├── Config.h                 # Hardware pins, session settings & mode switch
│   │   ├── DrivePrintTinyML.h       # Self-contained C++17 16-feature extractor & MLP engine
│   │   └── DrivePrintModelWeights.h # Auto-generated float32 neural network weights (~4.4 KB Flash)
│   ├── src/
│   │   └── main.cpp                 # 20 Hz MicroSD data collector & real-time FreeRTOS TinyML guard
│   └── train_esp32_model.py         # Dedicated trainer & exporter for physical MicroSD telemetry
└── platformio.ini                   # PlatformIO build configuration for ESP32-WROVER
```

---

## 🚀 Quick Start

### 1. Simulation & ML Pipeline (`sim/`)

```bash
# Install Python dependencies
pip install numpy pandas scikit-learn matplotlib joblib colorama

# Record 20 Hz driving telemetry from Forza Data Out (UDP 127.0.0.1:5000)
python sim/forza_logger.py

# Train Neural Network on Tracks A & B and run blind evaluation on Unseen Track D
python sim/train_model.py

# Launch real-time biometric guard (Live UDP stream or Driver Handover Demo)
python sim/live_guard.py --mode demo
```

### 2. Physical ESP32-WROVER Vehicle (`firmware/`)

```bash
# 1. Collect 5-minute 20 Hz MicroSD trials (DATA_COLLECTION_MODE = true in firmware/include/Config.h)
pio run --target upload

# 2. Copy '/Data' from MicroSD into 'firmware/Data/' and train/export embedded TinyML weights
python firmware/train_esp32_model.py

# 3. Switch DATA_COLLECTION_MODE to false in firmware/include/Config.h and flash real-time guard
pio run --target upload
```

---

## 📄 License

Distributed under the **MIT License**.
