/**
 * @file main.cpp
 * @brief Main ESP32-WROVER firmware for the DrivePrint Cyber-Physical Biometric Vehicle System.
 *
 * Supports two compile-time operating modes controlled by `DATA_COLLECTION_MODE` in `Config.h`:
 *  1. `DATA_COLLECTION_MODE == true`  : 5-minute 20 Hz MicroSD telemetry logger (6,000 samples/trial)
 *                                       writing into the exact `Training Data/` & `eval Data/` layout.
 *  2. `DATA_COLLECTION_MODE == false` : Real-time onboard TinyML driver authentication guard running
 *                                       every 0.5 seconds alongside deterministic 20 Hz actuator control
 *                                       and an asynchronous FreeRTOS Core 0 passive-buzzer alarm task.
 *
 * Power note: The Wi-Fi radio is intentionally never initialized to reduce ESP32-WROVER
 * peak current draw and avoid voltage droop on the shared 5.7 V regulated rail.
 */

#include <Arduino.h>
#include <ESP32Servo.h>
#include <ps5Controller.h>
#include <esp_system.h>
#include <atomic>
#include <cmath>
#include <ctype.h>
#include <stdint.h>
#include <string.h>
#include "Config.h"

#if DATA_COLLECTION_MODE
#include <FS.h>
#include <SD_MMC.h>
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#else
#include "DrivePrintTinyML.h"
#ifdef DRIVEPRINT_BENCHMARK_MODE
#include <esp_heap_caps.h>
#include <esp_timer.h>
#ifndef BENCH_TARGET_WINDOWS
#define BENCH_TARGET_WINDOWS 120U
#endif
#ifndef BENCH_BUZZER_STRESS_WINDOWS
#define BENCH_BUZZER_STRESS_WINDOWS 20U
#endif
static_assert(BENCH_TARGET_WINDOWS >= 10U && BENCH_TARGET_WINDOWS <= 1200U,
              "BENCH_TARGET_WINDOWS must lie within [10, 1200].");
static_assert(BENCH_BUZZER_STRESS_WINDOWS <= BENCH_TARGET_WINDOWS,
              "BENCH_BUZZER_STRESS_WINDOWS cannot exceed BENCH_TARGET_WINDOWS.");
#endif
#endif

#if defined(DRIVEPRINT_BENCHMARK_MODE) && DATA_COLLECTION_MODE
#error "DRIVEPRINT_BENCHMARK_MODE requires DATA_COLLECTION_MODE == false."
#endif

namespace {

// ============================================================================
// SHARED HARDWARE OBJECTS & TIMING CONSTANTS
// ============================================================================
Servo steeringServo;
Servo esc;

uint32_t lastSampleMs = 0;
float previousNormSteering = 0.0f;
float previousNormThrottle = 0.0f;

/**
 * @brief Thread-safe snapshot of PlayStation DualSense inputs synchronized across
 *        Core 0 (Bluetooth callback) and Core 1 (20 Hz control loop) via `g_ps5Mux`.
 */
struct Ps5Snapshot {
    int8_t lx;
    uint8_t r2;
    uint8_t l2;
    bool circle;
    bool cross;
    bool triangle;
    bool fresh;
    uint32_t lastPacketMs;
};

portMUX_TYPE g_ps5Mux = portMUX_INITIALIZER_UNLOCKED;
Ps5Snapshot g_ps5Snapshot = {0, 0, 0, false, false, false, false, 0UL};
std::atomic<uint32_t> g_ps5ConnectSeq{0};
uint32_t lastSeenConnectSeq = 0;

/**
 * @brief Clears the shared PS5 input snapshot atomically under `g_ps5Mux` so stale
 *        pre-disconnect controls or button states can never be actuated after reconnect.
 */
void clearPs5Snapshot() {
    portENTER_CRITICAL(&g_ps5Mux);
    g_ps5Snapshot = {0, 0, 0, false, false, false, false, 0UL};
    portEXIT_CRITICAL(&g_ps5Mux);
}

/**
 * @brief Conditionally clears the shared PS5 snapshot only if it still holds the
 *        exact stale `expectedLastPacketMs` timestamp observed by Core 1, preventing
 *        a TOCTOU race from discarding a fresh HID report written concurrently by Core 0.
 */
void clearStalePs5Snapshot(uint32_t expectedLastPacketMs) {
    portENTER_CRITICAL(&g_ps5Mux);
    if (g_ps5Snapshot.fresh && g_ps5Snapshot.lastPacketMs == expectedLastPacketMs) {
        g_ps5Snapshot = {0, 0, 0, false, false, false, false, 0UL};
    }
    portEXIT_CRITICAL(&g_ps5Mux);
}

/**
 * @brief Returns an atomic copy of the latest PS5 input snapshot for Core 1.
 */
Ps5Snapshot readPs5Snapshot() {
    Ps5Snapshot copy;
    portENTER_CRITICAL(&g_ps5Mux);
    copy = g_ps5Snapshot;
    portEXIT_CRITICAL(&g_ps5Mux);
    return copy;
}

/**
 * @brief Verifies that `snap` was populated by a live PS5 HID report and has not
 *        aged past `PS5_PACKET_TIMEOUT_MS`, using signed wrap-safe `millis()` arithmetic.
 *        Must be called after `readPs5Snapshot()` so `millis()` is sampled post-read.
 */
bool isPs5SnapshotFresh(const Ps5Snapshot& snap) {
    if (!snap.fresh) {
        return false;
    }
    const uint32_t nowMs = millis();
    const int32_t ageMs = static_cast<int32_t>(nowMs - snap.lastPacketMs);
    return (ageMs >= -static_cast<int32_t>(SAMPLE_INTERVAL_MS)) &&
           (ageMs <= static_cast<int32_t>(PS5_PACKET_TIMEOUT_MS));
}

/**
 * @brief Callback invoked by `ps5-esp32` on Core 0 on Bluetooth connection before
 *        the first live HID report arrives; invalidates any pre-disconnect snapshot
 *        and bumps the reconnect epoch so Core 1 never misses brief reconnects.
 */
void onPs5ConnectedEvent() {
    clearPs5Snapshot();
    g_ps5ConnectSeq.fetch_add(1, std::memory_order_release);
}

/**
 * @brief Callback invoked by `ps5-esp32` on Core 0 strictly after a fresh HID report
 *        has been copied into `ps5.data`; captures an atomic snapshot and stamps
 *        `lastPacketMs` via `millis()` under `g_ps5Mux`.
 */
void onPs5PacketEvent() {
    const Ps5Snapshot snap = {
        ps5.LStickX(),
        ps5.R2Value(),
        ps5.L2Value(),
        ps5.Circle(),
        ps5.Cross(),
        ps5.Triangle(),
        true,
        0UL
    };
    portENTER_CRITICAL(&g_ps5Mux);
    g_ps5Snapshot = snap;
    g_ps5Snapshot.lastPacketMs = millis();
    portEXIT_CRITICAL(&g_ps5Mux);
}

constexpr float FIXED_DT_SEC = static_cast<float>(SAMPLE_INTERVAL_MS) / 1000.0f; // 0.05 s (20 Hz)
constexpr uint32_t TARGET_TRIAL_SAMPLES = TRIAL_DURATION_MS / SAMPLE_INTERVAL_MS; // 6,000 samples

// Compile-time safety checks preventing inverted or out-of-range actuator endpoints and timings
static_assert(STEERING_MIN_DEG >= 0 && STEERING_MIN_DEG <= STEERING_CENTER_DEG &&
              STEERING_CENTER_DEG <= STEERING_MAX_DEG && STEERING_MAX_DEG <= 180,
              "Steering endpoints must satisfy 0 <= STEERING_MIN_DEG <= STEERING_CENTER_DEG <= STEERING_MAX_DEG <= 180.");
static_assert(SERVO_MIN_US >= 500 && SERVO_MIN_US < SERVO_MAX_US && SERVO_MAX_US <= 2500,
              "Servo pulse endpoints must satisfy 500 <= SERVO_MIN_US < SERVO_MAX_US <= 2500.");
static_assert(ESC_MIN_US >= 500 && ESC_MIN_US <= ESC_NEUTRAL_US &&
              ESC_NEUTRAL_US <= ESC_MAX_US && ESC_MAX_US <= 2500,
              "ESC pulse limits must satisfy 500 <= ESC_MIN_US <= ESC_NEUTRAL_US <= ESC_MAX_US <= 2500.");
static_assert(ESC_FAILSAFE_US >= ESC_MIN_US && ESC_FAILSAFE_US <= ESC_MAX_US,
              "ESC_FAILSAFE_US must lie within [ESC_MIN_US, ESC_MAX_US].");
static_assert(SAMPLE_INTERVAL_MS > 0UL && TRIAL_DURATION_MS >= SAMPLE_INTERVAL_MS,
              "Sampling interval and trial duration must be positive.");
static_assert(PS5_PACKET_TIMEOUT_MS >= SAMPLE_INTERVAL_MS && PS5_PACKET_TIMEOUT_MS <= 5000UL,
              "PS5_PACKET_TIMEOUT_MS must lie within [SAMPLE_INTERVAL_MS, 5000UL].");
static_assert(SD_FLUSH_EVERY_N_SAMPLES >= 1U,
              "SD_FLUSH_EVERY_N_SAMPLES must be at least 1.");
static_assert(SESSION_IS_AUTHORIZED == 0 || SESSION_IS_AUTHORIZED == 1,
              "SESSION_IS_AUTHORIZED must be 0 (Unauthorized) or 1 (Authorized).");

// ============================================================================
// PASSIVE BUZZER DRIVER & NON-BLOCKING BACKGROUND ALARM TASK
// ============================================================================
std::atomic<bool> g_alarmBuzzing{false};
#if !DATA_COLLECTION_MODE
SemaphoreHandle_t g_buzzerMutex = nullptr;
#endif

/**
 * @brief Generates a square-wave tone on a passive piezo buzzer without consuming
 *        ESP32 hardware LEDC timers reserved by `ESP32Servo` for Steering & ESC PWM.
 */
void safeBeep(uint32_t freqHz, uint32_t durationMs) {
    if (freqHz == 0 || durationMs == 0) return;
    const uint32_t periodUs = 1000000UL / freqHz;
    const uint32_t halfPeriodUs = periodUs / 2;
    if (periodUs == 0 || halfPeriodUs == 0) return;
    const uint32_t cycles = static_cast<uint32_t>(
        (static_cast<uint64_t>(durationMs) * 1000ULL) / periodUs);
    for (uint32_t i = 0; i < cycles; i++) {
        digitalWrite(BUZZER_PIN, HIGH);
        delayMicroseconds(halfPeriodUs);
        digitalWrite(BUZZER_PIN, LOW);
        delayMicroseconds(halfPeriodUs);
    }
}

#if !DATA_COLLECTION_MODE
/**
 * @brief FreeRTOS background task pinned to Core 0 so continuous unauthorized alarm
 *        beeps never introduce timing jitter into the 20 Hz control & TinyML loop.
 */
void alarmBuzzerTask(void* /*param*/) {
    for (;;) {
        if (g_alarmBuzzing.load(std::memory_order_relaxed)) {
            if (g_buzzerMutex != nullptr && xSemaphoreTake(g_buzzerMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
                if (g_alarmBuzzing.load(std::memory_order_relaxed)) {
                    safeBeep(2700, 150);
                }
                xSemaphoreGive(g_buzzerMutex);
            }
            vTaskDelay(pdMS_TO_TICKS(120));
        } else {
            if (g_buzzerMutex != nullptr && xSemaphoreTake(g_buzzerMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
                digitalWrite(BUZZER_PIN, LOW);
                xSemaphoreGive(g_buzzerMutex);
            }
            vTaskDelay(pdMS_TO_TICKS(40));
        }
    }
}

/**
 * @brief Plays a tone from Core 1 while holding `g_buzzerMutex`, guaranteeing
 *        race-free exclusive access to `BUZZER_PIN` across both ESP32 cores.
 */
void playToneLocked(uint32_t freqHz, uint32_t durationMs) {
    if (g_buzzerMutex == nullptr) {
        safeBeep(freqHz, durationMs);
        return;
    }
    if (xSemaphoreTake(g_buzzerMutex, pdMS_TO_TICKS(300)) == pdTRUE) {
        safeBeep(freqHz, durationMs);
        xSemaphoreGive(g_buzzerMutex);
    }
}
#endif

/**
 * @brief Maps ESP-IDF boot reset reason enum to a concise diagnostic string
 *        for objective brownout stress-test verification.
 */
const char* resetReasonToString(esp_reset_reason_t reason) {
    switch (reason) {
        case ESP_RST_POWERON:  return "POWERON";
        case ESP_RST_SW:       return "SOFTWARE";
        case ESP_RST_PANIC:    return "PANIC";
        case ESP_RST_INT_WDT:  return "INT_WDT";
        case ESP_RST_TASK_WDT: return "TASK_WDT";
        case ESP_RST_WDT:      return "WDT";
        case ESP_RST_BROWNOUT: return "BROWNOUT (VOLTAGE DROOP!)";
        case ESP_RST_EXT:      return "EXTERNAL_PIN";
        default:               return "OTHER";
    }
}

/**
 * @brief Immediately centers steering and sets the ESC to neutral stop.
 */
void applyFailsafe() {
    steeringServo.write(STEERING_CENTER_DEG);
    esc.writeMicroseconds(ESC_FAILSAFE_US);
}

/**
 * @brief Maps net signed throttle percentage [-100..+100] to ESC PWM microseconds.
 */
int throttleToPulse(float throttlePercent) {
    if (!std::isfinite(throttlePercent) || fabsf(throttlePercent) < 1.0f) {
        return ESC_NEUTRAL_US;
    }
    throttlePercent = constrain(throttlePercent, -100.0f, 100.0f);
    const float span = (throttlePercent >= 0.0f)
        ? static_cast<float>(ESC_MAX_US - ESC_NEUTRAL_US)
        : static_cast<float>(ESC_NEUTRAL_US - ESC_MIN_US);
    const int pulse = ESC_NEUTRAL_US + static_cast<int>(roundf(span * throttlePercent / 100.0f));
    return constrain(pulse, ESC_MIN_US, ESC_MAX_US);
}

/**
 * @brief Normalizes PlayStation DualSense analog triggers and left stick from an
 *        atomic `Ps5Snapshot`, applying deadband filtering and symmetric scaling to
 *        match Forza ranges: throttle [0..1], brake [0..1], steering [-1..1].
 */
void normalizeControlsFromSnapshot(const Ps5Snapshot& snap,
                                   float& outThrottle, float& outBrake, float& outSteering) {
    const int rawLx = snap.lx;   // Signed int8 range: [-128 .. +127]
    const int rawR2 = snap.r2;   // Unsigned uint8 range: [0 .. 255]
    const int rawL2 = snap.l2;   // Unsigned uint8 range: [0 .. 255]

    constexpr int TRIGGER_DEADBAND = 20;
    constexpr int STEERING_DEADBAND = 10;

    float normLx = 0.0f;
    if (rawLx > STEERING_DEADBAND) {
        normLx = static_cast<float>(rawLx - STEERING_DEADBAND) / static_cast<float>(127 - STEERING_DEADBAND);
    } else if (rawLx < -STEERING_DEADBAND) {
        normLx = static_cast<float>(rawLx + STEERING_DEADBAND) / static_cast<float>(128 - STEERING_DEADBAND);
    }

    const int filteredR2 = (rawR2 > TRIGGER_DEADBAND) ? (rawR2 - TRIGGER_DEADBAND) : 0;
    const int filteredL2 = (rawL2 > TRIGGER_DEADBAND) ? (rawL2 - TRIGGER_DEADBAND) : 0;

    outSteering = constrain(normLx, -1.0f, 1.0f);
    outThrottle = (filteredR2 > 0)
        ? constrain(static_cast<float>(filteredR2) / (255.0f - TRIGGER_DEADBAND), 0.0f, 1.0f)
        : 0.0f;
    outBrake = (filteredL2 > 0)
        ? constrain(static_cast<float>(filteredL2) / (255.0f - TRIGGER_DEADBAND), 0.0f, 1.0f)
        : 0.0f;
}

/**
 * @brief Drives physical steering servo and ESC motor outputs (honoring anti-stall
 *        mechanical endpoints and safety/alarm locks).
 *        Note: Endpoint trimming applies strictly to physical PWM actuation and
 *        never alters the raw normalized [-1, +1] biometric telemetry stream.
 */
void driveVehicleActuators(float normThrottle, float normBrake, float normSteering, bool immobilizeMotor = false) {
    const float safeSteer = std::isfinite(normSteering) ? constrain(normSteering, -1.0f, 1.0f) : 0.0f;
    const float steerSpan = (safeSteer >= 0.0f)
        ? static_cast<float>(STEERING_MAX_DEG - STEERING_CENTER_DEG)
        : static_cast<float>(STEERING_CENTER_DEG - STEERING_MIN_DEG);

    const int steeringDeg = constrain(
        static_cast<int>(roundf(STEERING_CENTER_DEG + safeSteer * steerSpan)),
        STEERING_MIN_DEG,
        STEERING_MAX_DEG);

    steeringServo.write(steeringDeg);
    if (!ENABLE_MOTOR_OUTPUT || immobilizeMotor || !std::isfinite(normThrottle) || !std::isfinite(normBrake)) {
        esc.writeMicroseconds(ESC_FAILSAFE_US);
    } else {
        const float netThrottlePercent = (normThrottle - normBrake) * 100.0f;
        esc.writeMicroseconds(throttleToPulse(netThrottlePercent));
    }
}

// ============================================================================
// MODE A: REAL-TIME BIOMETRIC TINYML GUARD ENGINE (DATA_COLLECTION_MODE == false)
// ============================================================================
#if !DATA_COLLECTION_MODE

DrivePrintBiometricGuard biometricGuard;
bool hasPreviousSample = false;
bool previousTriangle = false;

#ifdef DRIVEPRINT_BENCHMARK_MODE
constexpr size_t kBenchScalerBytes =
    sizeof(DrivePrintWeights::SCALER_MEAN) + sizeof(DrivePrintWeights::SCALER_SCALE);
constexpr size_t kBenchMlpBytes =
    sizeof(DrivePrintWeights::WEIGHTS_L1) + sizeof(DrivePrintWeights::BIASES_L1) +
    sizeof(DrivePrintWeights::WEIGHTS_L2) + sizeof(DrivePrintWeights::BIASES_L2) +
    sizeof(DrivePrintWeights::WEIGHTS_OUT) + sizeof(DrivePrintWeights::BIASES_OUT);
constexpr size_t kBenchTotalModelBytes = kBenchScalerBytes + kBenchMlpBytes;
constexpr size_t kBenchScalerParams = kBenchScalerBytes / sizeof(float);
constexpr size_t kBenchMlpParams = kBenchMlpBytes / sizeof(float);
constexpr size_t kBenchTotalModelParams = kBenchTotalModelBytes / sizeof(float);

uint32_t benchLatUs[BENCH_TARGET_WINDOWS] = {};
uint32_t benchSramBytes[BENCH_TARGET_WINDOWS] = {};
bool benchBuzzActive[BENCH_TARGET_WINDOWS] = {};
uint32_t benchActiveCount = 0;
uint32_t benchIdleSkipped = 0;
uint32_t benchAlarmWindows = 0;
uint32_t benchNonEvalCount = 0;
uint64_t benchNonEvalSumUs = 0;
uint32_t benchNonEvalMaxUs = 0;
uint32_t benchTickCount = 0;
uint64_t benchTickAbsErrSumUs = 0;
uint32_t benchTickMaxAbsErrUs = 0;
int64_t benchPrevTickUs = 0;
uint32_t benchInitFreeSramBytes = 0;
bool benchDone = false;

inline uint32_t benchFreeInternalSramBytes() {
    return static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
}

inline uint32_t benchMinFreeInternalSramBytes() {
    return static_cast<uint32_t>(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
}

inline uint32_t benchLargestInternalBlockBytes() {
    return static_cast<uint32_t>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
}

inline uint32_t benchFreePsramBytes() {
    return static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

double benchLinearPercentile(const uint32_t* sortedVals, uint32_t n, double pct) {
    if (n == 0U) return 0.0;
    if (n == 1U) return static_cast<double>(sortedVals[0]);
    const double pos = (pct / 100.0) * static_cast<double>(n - 1U);
    const uint32_t lo = static_cast<uint32_t>(pos);
    const uint32_t hi = (lo + 1U < n) ? (lo + 1U) : lo;
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(sortedVals[lo]) +
           frac * (static_cast<double>(sortedVals[hi]) - static_cast<double>(sortedVals[lo]));
}

void resetBenchmarkRun() {
    benchActiveCount = 0;
    benchIdleSkipped = 0;
    benchAlarmWindows = 0;
    benchNonEvalCount = 0;
    benchNonEvalSumUs = 0;
    benchNonEvalMaxUs = 0;
    benchTickCount = 0;
    benchTickAbsErrSumUs = 0;
    benchTickMaxAbsErrUs = 0;
    benchPrevTickUs = 0;
    benchDone = false;
}

void printBenchmarkReport() {
    const uint32_t n = benchActiveCount;
    if (n == 0U) return;

    uint32_t sortedLat[BENCH_TARGET_WINDOWS];
    double sumUs = 0.0;
    double sumSramB = 0.0;
    uint32_t minSramB = benchSramBytes[0];
    uint32_t maxSramB = benchSramBytes[0];

    uint32_t buzzOffCount = 0;
    double buzzOffSumUs = 0.0;
    uint32_t buzzOnCount = 0;
    double buzzOnSumUs = 0.0;

    for (uint32_t i = 0; i < n; i++) {
        sortedLat[i] = benchLatUs[i];
        sumUs += static_cast<double>(benchLatUs[i]);
        sumSramB += static_cast<double>(benchSramBytes[i]);
        if (benchSramBytes[i] < minSramB) minSramB = benchSramBytes[i];
        if (benchSramBytes[i] > maxSramB) maxSramB = benchSramBytes[i];
        if (benchBuzzActive[i]) {
            buzzOnCount++;
            buzzOnSumUs += static_cast<double>(benchLatUs[i]);
        } else {
            buzzOffCount++;
            buzzOffSumUs += static_cast<double>(benchLatUs[i]);
        }
    }
    std::sort(sortedLat, sortedLat + n);

    const double meanUs = sumUs / static_cast<double>(n);
    double sqDiff = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const double d = static_cast<double>(benchLatUs[i]) - meanUs;
        sqDiff += d * d;
    }
    const double stdUs = sqrt(sqDiff / static_cast<double>(n));
    const double minUs = static_cast<double>(sortedLat[0]);
    const double p50Us = benchLinearPercentile(sortedLat, n, 50.0);
    const double p95Us = benchLinearPercentile(sortedLat, n, 95.0);
    const double p99Us = benchLinearPercentile(sortedLat, n, 99.0);
    const double maxUs = static_cast<double>(sortedLat[n - 1U]);

    const double meanNonEvalUs = (benchNonEvalCount > 0U)
        ? (static_cast<double>(benchNonEvalSumUs) / static_cast<double>(benchNonEvalCount))
        : 0.0;
    const double meanTickErrUs = (benchTickCount > 0U)
        ? (static_cast<double>(benchTickAbsErrSumUs) / static_cast<double>(benchTickCount))
        : 0.0;

    const double meanSramKiB = (sumSramB / static_cast<double>(n)) / 1024.0;
    const double minSramKiB = static_cast<double>(minSramB) / 1024.0;
    const double lowWaterKiB = static_cast<double>(benchMinFreeInternalSramBytes()) / 1024.0;
    const double largestBlkKiB = static_cast<double>(benchLargestInternalBlockBytes()) / 1024.0;
    const double psramKiB = static_cast<double>(benchFreePsramBytes()) / 1024.0;

    const uint32_t win1Sram = benchSramBytes[0];
    const uint32_t win5Idx = (n >= 5U) ? 4U : 0U;
    const uint32_t win5Sram = benchSramBytes[win5Idx];
    const uint32_t lastSram = benchSramBytes[n - 1U];
    const int32_t driftWin1 = static_cast<int32_t>(lastSram) - static_cast<int32_t>(win1Sram);
    const int32_t driftWin5 = static_cast<int32_t>(lastSram) - static_cast<int32_t>(win5Sram);

    Serial.println("\n================ BENCHMARK_REPORT_BEGIN ================");
    Serial.printf("Report Tag              : PRODUCTION_EXACT_%lu_ACTIVE_WINDOWS\n", static_cast<unsigned long>(n));
    Serial.printf("CPU Clock               : %lu MHz\n", static_cast<unsigned long>(getCpuFrequencyMhz()));
    Serial.printf("Reset Reason            : %s\n", resetReasonToString(esp_reset_reason()));
    Serial.printf("Guard Threshold (tau*)  : %.2f (Unlock Hysteresis: %.2f, Counter: [0..%u])\n",
                  biometricGuard.threshold(),
                  fmaxf(biometricGuard.threshold(), fminf(biometricGuard.threshold() + 0.10f, 0.95f)),
                  GUARD_ALARM_CONSECUTIVE_WINDOWS);
    Serial.printf("Active Windows Measured : %lu (IDLE skipped: %lu, Guard ALARM windows: %lu)\n",
                  static_cast<unsigned long>(n),
                  static_cast<unsigned long>(benchIdleSkipped),
                  static_cast<unsigned long>(benchAlarmWindows));
    Serial.println("--------------------------------------------------------");
    Serial.println("1) Full-Window Processing Latency (Features + Scaling + MLP + Smoothing):");
    Serial.printf("   Mean                 : %.3f ms (%.1f us)  [Target < 5.0 ms]\n", meanUs / 1000.0, meanUs);
    Serial.printf("   Std Dev (pop)        : %.3f ms (%.1f us)\n", stdUs / 1000.0, stdUs);
    Serial.printf("   Min / Median (P50)   : %.3f ms (%.0f us) / %.3f ms (%.1f us)\n",
                  minUs / 1000.0, minUs, p50Us / 1000.0, p50Us);
    Serial.printf("   P95 / P99 / Max      : %.3f ms (%.1f us) / %.3f ms (%.1f us) / %.3f ms (%.0f us)\n",
                  p95Us / 1000.0, p95Us, p99Us / 1000.0, p99Us, maxUs / 1000.0, maxUs);
    if (buzzOffCount > 0U) {
        Serial.printf("   Buzzer OFF Mean      : %.3f ms (%.1f us, N=%lu)\n",
                      (buzzOffSumUs / buzzOffCount) / 1000.0, buzzOffSumUs / buzzOffCount,
                      static_cast<unsigned long>(buzzOffCount));
    }
    if (buzzOnCount > 0U) {
        Serial.printf("   Buzzer ON  Mean      : %.3f ms (%.1f us, N=%lu, Core 0 safeBeep active)\n",
                      (buzzOnSumUs / buzzOnCount) / 1000.0, buzzOnSumUs / buzzOnCount,
                      static_cast<unsigned long>(buzzOnCount));
    }
    Serial.printf("   Non-eval 20Hz Push   : mean %.1f us, max %lu us (N=%lu)\n",
                  meanNonEvalUs, static_cast<unsigned long>(benchNonEvalMaxUs),
                  static_cast<unsigned long>(benchNonEvalCount));
    Serial.printf("   20Hz Tick Jitter     : mean |err| %.1f us, max |err| %lu us (N=%lu)\n",
                  meanTickErrUs, static_cast<unsigned long>(benchTickMaxAbsErrUs),
                  static_cast<unsigned long>(benchTickCount));
    Serial.println("--------------------------------------------------------");
    Serial.println("2) Free Internal SRAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT):");
    Serial.printf("   Pre-BT Init SRAM     : %.1f KiB (%lu B)\n",
                  static_cast<double>(benchInitFreeSramBytes) / 1024.0,
                  static_cast<unsigned long>(benchInitFreeSramBytes));
    Serial.printf("   Mean Free SRAM       : %.1f KiB  [Target > 50.0 KiB]\n", meanSramKiB);
    Serial.printf("   Min Free SRAM (run)  : %.1f KiB (%lu B; boot low-water: %.1f KiB)\n",
                  minSramKiB, static_cast<unsigned long>(minSramB), lowWaterKiB);
    Serial.printf("   Largest Free Block   : %.1f KiB | Free PSRAM: %.1f KiB\n", largestBlkKiB, psramKiB);
    Serial.println("--------------------------------------------------------");
    Serial.println("3) Model & Scaler Flash Footprint (DrivePrintModelWeights.h):");
    Serial.printf("   Scaler Parameters    : %lu float32 = %lu B\n",
                  static_cast<unsigned long>(kBenchScalerParams),
                  static_cast<unsigned long>(kBenchScalerBytes));
    Serial.printf("   MLP Parameters       : %lu float32 = %lu B\n",
                  static_cast<unsigned long>(kBenchMlpParams),
                  static_cast<unsigned long>(kBenchMlpBytes));
    Serial.printf("   Total Model + Scaler : %lu float32 = %lu B (%.2f KiB)  [Target < 32.0 KiB]\n",
                  static_cast<unsigned long>(kBenchTotalModelParams),
                  static_cast<unsigned long>(kBenchTotalModelBytes),
                  static_cast<double>(kBenchTotalModelBytes) / 1024.0);
    Serial.println("--------------------------------------------------------");
    Serial.println("4) Steady-State Heap Drift & Static Engine Object:");
    Serial.printf("   Static Guard Object  : %lu B (sizeof(DrivePrintBiometricGuard))\n",
                  static_cast<unsigned long>(sizeof(DrivePrintBiometricGuard)));
    Serial.printf("   Heap Win#1 -> Last   : %ld B (%lu -> %lu B)\n",
                  static_cast<long>(driftWin1),
                  static_cast<unsigned long>(win1Sram),
                  static_cast<unsigned long>(lastSram));
    Serial.printf("   Heap Win#5 -> Last   : %ld B (%lu -> %lu B)  [Target: 0 B]\n",
                  static_cast<long>(driftWin5),
                  static_cast<unsigned long>(win5Sram),
                  static_cast<unsigned long>(lastSram));
    Serial.println("================= BENCHMARK_REPORT_END =================\n");
}
#endif

/**
 * @brief Detects any Core 0 Bluetooth reconnect event (including brief disconnect/reconnect
 *        cycles completed while Core 1 was blocked) and resets Guard Mode state cleanly.
 */
bool consumePs5ReconnectEvent() {
    const uint32_t seq = g_ps5ConnectSeq.load(std::memory_order_acquire);
    if (seq == lastSeenConnectSeq) {
        return false;
    }
    lastSeenConnectSeq = seq;
    g_alarmBuzzing.store(false, std::memory_order_relaxed);
    biometricGuard.reset();
    hasPreviousSample = false;
    previousTriangle = false;
#ifdef DRIVEPRINT_BENCHMARK_MODE
    benchPrevTickUs = 0;
#endif
    return true;
}

/**
 * @brief Executes one 20 Hz real-time biometric guard cycle: reads PlayStation inputs,
 *        computes first-order derivatives, evaluates the TinyML window every 0.5 s,
 *        updates buzzer alarm state, and actuates steering/ESC outputs.
 */
void tickLiveGuard20Hz() {
    consumePs5ReconnectEvent();
    const bool connected = ps5.isConnected();
    if (!connected) {
        applyFailsafe();
        clearPs5Snapshot();
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
        hasPreviousSample = false;
        previousTriangle = false;
        biometricGuard.reset();
#ifdef DRIVEPRINT_BENCHMARK_MODE
        benchPrevTickUs = 0;
#endif
        return;
    }

    const Ps5Snapshot snap = readPs5Snapshot();
    if (!isPs5SnapshotFresh(snap)) {
        applyFailsafe();
        if (snap.fresh) {
            clearStalePs5Snapshot(snap.lastPacketMs);
        }
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
        hasPreviousSample = false;
        previousTriangle = false;
        biometricGuard.reset();
#ifdef DRIVEPRINT_BENCHMARK_MODE
        benchPrevTickUs = 0;
#endif
        return;
    }

    const bool triangle = snap.triangle;

    // Triangle button manually resets guard state, derivative history, and active alarm
    if (triangle && !previousTriangle) {
        biometricGuard.reset();
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
        hasPreviousSample = false;
#ifdef DRIVEPRINT_BENCHMARK_MODE
        resetBenchmarkRun();
        Serial.println("[BENCH] Manual reset via Triangle button — restarting benchmark capture.");
#else
        Serial.println("[GUARD] Manual state reset via Triangle button.");
#endif
    }
    previousTriangle = triangle;

    float normThrottle = 0.0f, normBrake = 0.0f, normSteering = 0.0f;
    normalizeControlsFromSnapshot(snap, normThrottle, normBrake, normSteering);

    float dThrottle = 0.0f, dSteering = 0.0f;
    if (hasPreviousSample) {
        dThrottle = (normThrottle - previousNormThrottle) / FIXED_DT_SEC;
        dSteering = (normSteering - previousNormSteering) / FIXED_DT_SEC;
    } else {
        hasPreviousSample = true;
    }
    previousNormThrottle = normThrottle;
    previousNormSteering = normSteering;

#ifdef DRIVEPRINT_BENCHMARK_MODE
    const int64_t tickNowUs = esp_timer_get_time();
    if (!benchDone && benchPrevTickUs > 0) {
        const int64_t tickDtUs = tickNowUs - benchPrevTickUs;
        const int64_t expectedTickUs = static_cast<int64_t>(SAMPLE_INTERVAL_MS) * 1000LL;
        const uint32_t absErrUs = static_cast<uint32_t>(tickDtUs >= expectedTickUs
            ? (tickDtUs - expectedTickUs)
            : (expectedTickUs - tickDtUs));
        benchTickCount++;
        benchTickAbsErrSumUs += absErrUs;
        if (absErrUs > benchTickMaxAbsErrUs) {
            benchTickMaxAbsErrUs = absErrUs;
        }
    }
    benchPrevTickUs = tickNowUs;

    const bool benchStressPhase =
        (!benchDone) &&
        (BENCH_BUZZER_STRESS_WINDOWS > 0U) &&
        (benchActiveCount >= (BENCH_TARGET_WINDOWS - BENCH_BUZZER_STRESS_WINDOWS));
    if (benchStressPhase) {
        // Pre-engage Core 0 safeBeep() task so active inference runs under concurrent buzzer load
        g_alarmBuzzing.store(true, std::memory_order_relaxed);
    }

    const int64_t evalStartUs = esp_timer_get_time();
    const GuardEvaluationResult res = biometricGuard.pushSample(
        normThrottle, normBrake, normSteering, dThrottle, dSteering);
    const uint32_t evalLatUs = static_cast<uint32_t>(esp_timer_get_time() - evalStartUs);
    const uint32_t freeSramNowB = benchFreeInternalSramBytes();

    const bool alarmActive = (res.state == GuardState::ALARM);
    const bool effectiveBuzz = alarmActive || benchStressPhase;
    g_alarmBuzzing.store(effectiveBuzz, std::memory_order_relaxed);

    // Actuate steering & ESC (motor output disabled by default in esp32-wrover-bench for desk safety)
    driveVehicleActuators(normThrottle, normBrake, normSteering,
                          alarmActive && GUARD_DISABLE_MOTOR_ON_ALARM);

    if (!benchDone) {
        if (!res.evaluated) {
            benchNonEvalCount++;
            benchNonEvalSumUs += evalLatUs;
            if (evalLatUs > benchNonEvalMaxUs) {
                benchNonEvalMaxUs = evalLatUs;
            }
        } else if (res.state == GuardState::IDLE) {
            benchIdleSkipped++;
        } else if (benchActiveCount < BENCH_TARGET_WINDOWS) {
            benchLatUs[benchActiveCount] = evalLatUs;
            benchSramBytes[benchActiveCount] = freeSramNowB;
            benchBuzzActive[benchActiveCount] = effectiveBuzz;
            if (alarmActive) {
                benchAlarmWindows++;
            }
            benchActiveCount++;

            const char* stateShort = alarmActive ? "ALARM" : "AUTHORIZED";
            Serial.printf(
                "[WIN %03lu/%03u] Lat: %.3f ms (%lu us) | %-10s | SmoothP: %.2f (Raw: %.2f) | Streak: %lu/%u | SRAM: %lu B (%.1f KiB) | Buzzer: %s | Phase: %s\n",
                static_cast<unsigned long>(benchActiveCount),
                BENCH_TARGET_WINDOWS,
                static_cast<double>(evalLatUs) / 1000.0,
                static_cast<unsigned long>(evalLatUs),
                stateShort,
                res.smoothProb,
                res.rawProb,
                static_cast<unsigned long>(res.unauthStreak),
                GUARD_ALARM_CONSECUTIVE_WINDOWS,
                static_cast<unsigned long>(freeSramNowB),
                static_cast<double>(freeSramNowB) / 1024.0,
                effectiveBuzz ? "ON" : "OFF",
                benchStressPhase ? "BUZZ_LOAD" : "LIVE");

            if (benchActiveCount >= BENCH_TARGET_WINDOWS) {
                benchDone = true;
                g_alarmBuzzing.store(false, std::memory_order_relaxed);
                printBenchmarkReport();
                Serial.println("[BENCH] Complete! Press TRIANGLE on PS5 to run another capture, or unplug safely.");
            }
        }
    }
#else
    // Push 20 Hz sample into TinyML circular window (evaluates every 0.5s = 10 samples)
    const GuardEvaluationResult res = biometricGuard.pushSample(
        normThrottle, normBrake, normSteering, dThrottle, dSteering);

    const bool alarmActive = (res.state == GuardState::ALARM);
    g_alarmBuzzing.store(alarmActive, std::memory_order_relaxed);

    // Actuate steering & ESC (optionally immobilizes motor during alarm if enabled in Config.h)
    driveVehicleActuators(normThrottle, normBrake, normSteering,
                          alarmActive && GUARD_DISABLE_MOTOR_ON_ALARM);

    if (res.evaluated) {
        const char* stateStr = (res.state == GuardState::IDLE)
            ? "IDLE (PARKED)"
            : (res.state == GuardState::ALARM ? "UNAUTHORIZED [ALARM!]" : "AUTHORIZED [OK]");

        Serial.printf("[GUARD] %-21s | SmoothProb: %.2f (Raw: %.2f, Th: %.2f) | Streak: %lu/%u | Buzzer: %s\n",
                      stateStr,
                      res.smoothProb,
                      res.rawProb,
                      biometricGuard.threshold(),
                      static_cast<unsigned long>(res.unauthStreak),
                      GUARD_ALARM_CONSECUTIVE_WINDOWS,
                      alarmActive ? "ON (BUZZING)" : "OFF");
    }
#endif
}

#else
// ============================================================================
// MODE B: 5-MINUTE 20 Hz MICROSD TELEMETRY DATA COLLECTOR (DATA_COLLECTION_MODE == true)
// ============================================================================

File trialFile;
bool sdReady = false;
bool trialActive = false;
uint32_t currentRunNumber = 1;
uint32_t sampleSequence = 0;
uint32_t samplesSinceFlush = 0;
size_t expectedFileBytes = 0;
uint32_t trialStartMs = 0;
String trialPath;
bool previousCircle = false;
bool previousCross = false;
bool resetDerivAfterDisconnect = false;

/** @brief Plays a 4-tone ascending chime signaling clean 5-minute recording completion. */
void beepTrialComplete() {
    safeBeep(2000, 180);
    delay(80);
    safeBeep(2400, 180);
    delay(80);
    safeBeep(2800, 180);
    delay(80);
    safeBeep(3100, 450);
}

/** @brief Plays a 2-tone confirmation chime when a new MicroSD recording begins. */
void beepTrialStarted() {
    safeBeep(2200, 140);
    delay(60);
    safeBeep(2600, 140);
}

/** @brief Plays a low double-beep on SD error or manual early trial cancellation. */
void beepError() {
    safeBeep(550, 250);
    delay(100);
    safeBeep(550, 250);
}

/** @brief Returns true if the current session targets the zero-shot Open-Set cohort. */
bool isOpenSetConfigured() {
    return (strcasecmp(SESSION_SET_TYPE, "open") == 0) || (strcasecmp(SESSION_SET_TYPE, "o") == 0);
}

/** @brief Normalizes `SESSION_TRACK` to uppercase {'A', 'B', 'U'}, defaulting to 'A'. */
char normalizedTrackChar() {
    const char t = static_cast<char>(toupper(static_cast<unsigned char>(SESSION_TRACK)));
    if (t != 'A' && t != 'B' && t != 'U') return 'A';
    return t;
}

/** @brief Sanitizes a configured driver identifier for FAT32 filenames and unquoted CSV rows. */
void sanitizeDriverName(const char* raw, char* out, size_t outSize) {
    if (out == nullptr || outSize == 0) return;
    size_t j = 0;
    if (raw != nullptr) {
        for (size_t i = 0; raw[i] != '\0' && j + 1 < outSize; i++) {
            const unsigned char ch = static_cast<unsigned char>(raw[i]);
            if (ch <= 0x1FU || ch == 0x7FU) continue;
            if (ch == '/' || ch == '\\' || ch == '*' || ch == '?' ||
                ch == ':' || ch == '"' || ch == '<' || ch == '>' ||
                ch == '|' || ch == ',') {
                continue;
            }
            // Skip leading spaces, dots, and CSV formula prefixes (=, +, -, @) before filling output
            if (j == 0 && (ch == ' ' || ch == '.' || ch == '=' || ch == '+' || ch == '-' || ch == '@')) {
                continue;
            }
            out[j++] = static_cast<char>(ch);
        }
    }
    while (j > 0 && (out[j - 1] == ' ' || out[j - 1] == '.')) {
        j--;
    }
    if (j == 0) {
        snprintf(out, outSize, "%s", "Owner");
        return;
    }
    out[j] = '\0';
}

/** @brief Returns a cached FAT32- and CSV-safe driver identifier (max 32 chars). */
const char* safeDriverName() {
    static char cached[33] = {};
    static bool initialized = false;
    if (!initialized) {
        sanitizeDriverName(SESSION_DRIVER_NAME, cached, sizeof(cached));
        initialized = true;
    }
    return cached;
}

/** @brief Ensures `path` exists as a directory on MicroSD (rejects conflicting regular files). */
bool ensureDirectoryExists(const char* path) {
    return SD_MMC.mkdir(path);
}

/**
 * @brief Creates the structured split directory tree on the MicroSD card if not yet present.
 */
bool initializeSdHierarchy() {
    return ensureDirectoryExists(SD_DATA_ROOT) &&
           ensureDirectoryExists(SD_DATA_ROOT "/Training Data") &&
           ensureDirectoryExists(SD_DATA_ROOT "/eval Data") &&
           ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Authorized_U_data") &&
           ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Closed Set") &&
           ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Open Set");
}

/**
 * @brief Selects the destination split folder based on authorization status, track, and set type.
 */
String resolveTargetFolder() {
    const char track = normalizedTrackChar();
    if (SESSION_IS_AUTHORIZED == 1) {
        return (track == 'U')
            ? String(SD_DATA_ROOT "/eval Data/Authorized_U_data")
            : String(SD_DATA_ROOT "/Training Data");
    }
    if (isOpenSetConfigured()) {
        return String(SD_DATA_ROOT "/eval Data/Open Set");
    }
    return (track == 'U')
        ? String(SD_DATA_ROOT "/eval Data/Closed Set")
        : String(SD_DATA_ROOT "/Training Data");
}

/**
 * @brief Scans a directory to find the highest existing `_Run<N>` index for an Authorized driver.
 */
uint32_t findMaxAuthorizedRunInDir(const char* dirPath, const char* driverName, char track) {
    uint32_t maxRun = 0;
    File dir = SD_MMC.open(dirPath);
    if (!dir) return 0;
    if (!dir.isDirectory()) {
        dir.close();
        return 0;
    }

    char prefix[96];
    const int prefixWritten = snprintf(prefix, sizeof(prefix), "driveprint_%s_Track%c_Run", driverName, track);
    if (prefixWritten <= 0 || static_cast<size_t>(prefixWritten) >= sizeof(prefix)) {
        dir.close();
        return 0;
    }
    const size_t prefixLen = static_cast<size_t>(prefixWritten);

    bool isDir = false;
    String entryName = dir.getNextFileName(&isDir);
    while (entryName.length() > 0) {
        if (!isDir) {
            const char* rawName = entryName.c_str();
            const char* baseName = strrchr(rawName, '/');
            baseName = baseName ? (baseName + 1) : rawName;
            if (strncasecmp(baseName, prefix, prefixLen) == 0 &&
                isdigit(static_cast<unsigned char>(baseName[prefixLen]))) {
                char* endPtr = nullptr;
                errno = 0;
                const unsigned long parsedRun = strtoul(baseName + prefixLen, &endPtr, 10);
                const bool validCsvTail = (endPtr != nullptr) && (
                    (strcasecmp(endPtr, ".csv") == 0) ||
                    (strncasecmp(endPtr, "_under5min_", 11) == 0 &&
                     strlen(endPtr) >= 15 &&
                     strcasecmp(endPtr + strlen(endPtr) - 4, ".csv") == 0)
                );
                if (errno == 0 && validCsvTail &&
                    parsedRun < UINT32_MAX &&
                    parsedRun > maxRun) {
                    maxRun = static_cast<uint32_t>(parsedRun);
                }
            }
        }
        isDir = false;
        entryName = dir.getNextFileName(&isDir);
    }
    dir.close();
    return maxRun;
}

/**
 * @brief Generates a non-colliding output CSV path matching `sim/forza_logger.py` conventions.
 */
String buildSessionFilePath(uint32_t& outRunNumber) {
    const String targetDir = resolveTargetFolder();
    const char track = normalizedTrackChar();
    const char* driver = safeDriverName();

    if (SESSION_IS_AUTHORIZED == 1) {
        uint32_t highest = findMaxAuthorizedRunInDir(SD_DATA_ROOT "/Training Data", driver, track);
        uint32_t highestU = findMaxAuthorizedRunInDir(SD_DATA_ROOT "/eval Data/Authorized_U_data", driver, track);
        if (highestU > highest) highest = highestU;

        outRunNumber = (highest < UINT32_MAX) ? (highest + 1) : UINT32_MAX;
        char pathBuf[192];
        int n = snprintf(pathBuf, sizeof(pathBuf), "%s/driveprint_%s_Track%c_Run%lu.csv",
                         targetDir.c_str(), driver, track, static_cast<unsigned long>(outRunNumber));
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(pathBuf)) {
            return String();
        }
        uint32_t attempts = 0;
        while (SD_MMC.exists(pathBuf) && outRunNumber < UINT32_MAX && attempts < 10000U) {
            outRunNumber++;
            attempts++;
            n = snprintf(pathBuf, sizeof(pathBuf), "%s/driveprint_%s_Track%c_Run%lu.csv",
                         targetDir.c_str(), driver, track, static_cast<unsigned long>(outRunNumber));
            if (n <= 0 || static_cast<size_t>(n) >= sizeof(pathBuf)) {
                return String();
            }
        }
        if (SD_MMC.exists(pathBuf)) {
            return String();
        }
        return String(pathBuf);
    } else {
        outRunNumber = 1;
        char baseBuf[160];
        const int n = snprintf(baseBuf, sizeof(baseBuf), "%s/driveprint_%s_Track%c",
                               targetDir.c_str(), driver, track);
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(baseBuf)) {
            return String();
        }

        String candidate = String(baseBuf) + ".csv";
        uint32_t suffix = 2;
        uint32_t attempts = 0;
        while (SD_MMC.exists(candidate.c_str()) && suffix < UINT32_MAX && attempts < 10000U) {
            candidate = String(baseBuf) + "_" + String(suffix) + ".csv";
            outRunNumber = suffix;
            suffix++;
            attempts++;
        }
        if (SD_MMC.exists(candidate.c_str())) {
            return String();
        }
        return candidate;
    }
}

/**
 * @brief Flushes the active MicroSD CSV stream and verifies on-disk persistence
 *        via POSIX `stat()`, because Arduino-ESP32 `File::flush()` discards I/O errors.
 */
bool flushAndVerifyTrialFile() {
    if (!trialFile) return false;
    trialFile.flush();
    struct stat st;
    const String vfsPath = String(SD_MOUNT_POINT) + trialPath;
    if (stat(vfsPath.c_str(), &st) != 0) {
        return false;
    }
    return (st.st_size >= 0) && (static_cast<size_t>(st.st_size) >= expectedFileBytes);
}

/**
 * @brief Engages neutral failsafe, flushes and verifies a completed 5-minute recording,
 *        closes the file, and plays the 4-tone completion chime.
 */
void finalizeTrial() {
    if (!trialActive) return;
    applyFailsafe();
    clearPs5Snapshot();
    const uint32_t elapsedSec = (millis() - trialStartMs) / 1000UL;
    bool flushOk = false;
    if (trialFile) {
        flushOk = flushAndVerifyTrialFile();
        trialFile.close();
    }
    trialActive = false;
    expectedFileBytes = 0;
    if (!flushOk) {
        sdReady = false;
        beepError();
        lastSampleMs = millis();
        Serial.printf("\n[SD] ERROR: Final flush/stat verification failed for: %s\n",
                      trialPath.c_str());
        return;
    }
    beepTrialComplete();
    lastSampleMs = millis();
    Serial.printf("\n[TRIAL COMPLETE] 5-minute recording (%lu s, %lu samples) saved to: %s\n",
                  static_cast<unsigned long>(elapsedSec),
                  static_cast<unsigned long>(sampleSequence),
                  trialPath.c_str());
}

/**
 * @brief Immediately engages failsafe, safely stops an active recording early (via CROSS
 *        button or SD write error), verifies flush persistence on healthy cards, and
 *        renames the file with an `_under5min_<MM>m<SS>s.csv` tag.
 */
void cancelTrialEarly(bool sdError = false) {
    if (!trialActive) return;
    applyFailsafe();
    clearPs5Snapshot();
    const uint32_t elapsedSec = (millis() - trialStartMs) / 1000UL;
    bool flushOk = false;
    if (trialFile) {
        if (!sdError) {
            flushOk = flushAndVerifyTrialFile();
        }
        trialFile.close();
    }
    trialActive = false;
    expectedFileBytes = 0;

    if (sdError || !flushOk) {
        sdReady = false;
        beepError();
        lastSampleMs = millis();
        Serial.printf("\n[SD] ERROR: Recording aborted after %lu s due to MicroSD write/flush failure: %s\n",
                      static_cast<unsigned long>(elapsedSec), trialPath.c_str());
        return;
    }

    String basePath = trialPath;
    if (basePath.endsWith(".csv")) {
        basePath = basePath.substring(0, basePath.length() - 4);
    }
    char suffix[48];
    snprintf(suffix, sizeof(suffix), "_under5min_%02lum%02lus",
             static_cast<unsigned long>(elapsedSec / 60),
             static_cast<unsigned long>(elapsedSec % 60));
    // Ensure rename target never collides on FAT32 if two trials cancel at the same duration
    String newPath = basePath + String(suffix) + ".csv";
    uint32_t dupSuffix = 2;
    while (SD_MMC.exists(newPath.c_str()) && dupSuffix < 10000U) {
        newPath = basePath + String(suffix) + "_" + String(dupSuffix) + ".csv";
        dupSuffix++;
    }
    const bool renamed = (!SD_MMC.exists(newPath.c_str())) &&
                         SD_MMC.rename(trialPath.c_str(), newPath.c_str());
    if (renamed) {
        trialPath = newPath;
    }
    beepError();
    lastSampleMs = millis();
    if (renamed) {
        Serial.printf("\n[TRIAL STOPPED EARLY] Preserved (%lu s) as: %s\n",
                      static_cast<unsigned long>(elapsedSec), trialPath.c_str());
    } else {
        Serial.printf("\n[TRIAL STOPPED EARLY] WARNING: Failed to rename truncated (%lu s) file; remains at: %s\n",
                      static_cast<unsigned long>(elapsedSec), trialPath.c_str());
    }
}

/**
 * @brief Engages failsafe, opens and verifies a new CSV file on MicroSD, plays the start
 *        chime, and schedules Sample 0 immediately at `t = 0.000 s` after the chime finishes.
 */
bool startTrial() {
    if (trialActive) return false;
    applyFailsafe();
    clearPs5Snapshot();
    if (!sdReady) {
        Serial.println("[SD] ERROR: MicroSD card not ready!");
        beepError();
        lastSampleMs = millis();
        return false;
    }
    trialPath = buildSessionFilePath(currentRunNumber);
    if (trialPath.length() == 0) {
        Serial.println("[SD] ERROR: Could not allocate a non-colliding CSV path!");
        beepError();
        lastSampleMs = millis();
        return false;
    }
    trialFile = SD_MMC.open(trialPath.c_str(), FILE_WRITE);
    if (!trialFile) {
        Serial.printf("[SD] ERROR: Failed to create file: %s\n", trialPath.c_str());
        beepError();
        lastSampleMs = millis();
        return false;
    }

    expectedFileBytes = 0;
    char headerBuf[128];
    const int headerLen = snprintf(
        headerBuf,
        sizeof(headerBuf),
        "%s",
        "timestamp_s,driver_name,is_authorized,track,run_number,throttle,brake,steering,d_throttle,d_steering\n");
    if (headerLen <= 0 || static_cast<size_t>(headerLen) >= sizeof(headerBuf)) {
        Serial.printf("[SD] ERROR: CSV header formatting failed for: %s\n", trialPath.c_str());
        trialFile.close();
        sdReady = false;
        beepError();
        lastSampleMs = millis();
        return false;
    }
    const size_t expectedHeaderBytes = static_cast<size_t>(headerLen);
    const size_t headerWritten = trialFile.write(
        reinterpret_cast<const uint8_t*>(headerBuf), expectedHeaderBytes);
    expectedFileBytes = expectedHeaderBytes;
    if (headerWritten != expectedHeaderBytes || !flushAndVerifyTrialFile()) {
        Serial.printf("[SD] ERROR: Failed writing/flushing CSV header to: %s\n", trialPath.c_str());
        trialFile.close();
        expectedFileBytes = 0;
        sdReady = false;
        beepError();
        lastSampleMs = millis();
        return false;
    }

    // Play start confirmation chime BEFORE resetting hardware sample clock to avoid initial tick skew
    clearPs5Snapshot();
    beepTrialStarted();

    sampleSequence = 0;
    samplesSinceFlush = 0;
    previousNormThrottle = 0.0f;
    previousNormSteering = 0.0f;
    resetDerivAfterDisconnect = false;
    trialStartMs = millis();
    // Schedule Sample 0 at t = 0.000 s so a 5-minute trial captures all 6,000 samples (0.000..299.950 s)
    lastSampleMs = trialStartMs - SAMPLE_INTERVAL_MS;
    trialActive = true;

    Serial.printf("\n[TRIAL STARTED] File: %s\n", trialPath.c_str());
    return true;
}

/**
 * @brief Formats and appends a single 20 Hz telemetry row to the active MicroSD CSV,
 *        verifying exact write length and periodic on-disk flush persistence via `stat()`.
 */
void writeSample(float timestamp_s, float throttle, float brake, float steering,
                 float dThrottle, float dSteering) {
    if (!trialActive || !trialFile) return;

    char rowBuf[256];
    const int rowLen = snprintf(
        rowBuf,
        sizeof(rowBuf),
        "%.3f,%s,%d,%c,%lu,%.4f,%.4f,%.4f,%.4f,%.4f\n",
        timestamp_s,
        safeDriverName(),
        SESSION_IS_AUTHORIZED ? 1 : 0,
        normalizedTrackChar(),
        static_cast<unsigned long>(currentRunNumber),
        throttle, brake, steering, dThrottle, dSteering);

    if (rowLen <= 0 || static_cast<size_t>(rowLen) >= sizeof(rowBuf)) {
        Serial.println("[SD] ERROR: CSV row formatting failed or truncated!");
        sdReady = false;
        cancelTrialEarly(true);
        return;
    }

    const size_t expectedRowBytes = static_cast<size_t>(rowLen);
    const size_t written = trialFile.write(
        reinterpret_cast<const uint8_t*>(rowBuf), expectedRowBytes);
    if (written != expectedRowBytes) {
        Serial.printf("[SD] ERROR: Short write (%u/%u bytes) to: %s\n",
                      static_cast<unsigned int>(written),
                      static_cast<unsigned int>(expectedRowBytes),
                      trialPath.c_str());
        sdReady = false;
        cancelTrialEarly(true);
        return;
    }

    expectedFileBytes += expectedRowBytes;
    if (++samplesSinceFlush >= SD_FLUSH_EVERY_N_SAMPLES) {
        samplesSinceFlush = 0;
        if (!flushAndVerifyTrialFile()) {
            Serial.printf("[SD] ERROR: MicroSD flush/stat verification failed for: %s\n",
                          trialPath.c_str());
            sdReady = false;
            cancelTrialEarly(true);
            return;
        }
    }
}

/**
 * @brief Detects any Core 0 Bluetooth reconnect event (including brief disconnect/reconnect
 *        cycles completed while Core 1 was blocked during audio chimes or SD flushes) and
 *        resets button edge trackers and post-reconnect derivative continuity cleanly.
 */
bool consumePs5ReconnectEvent() {
    const uint32_t seq = g_ps5ConnectSeq.load(std::memory_order_acquire);
    if (seq == lastSeenConnectSeq) {
        return false;
    }
    lastSeenConnectSeq = seq;
    g_alarmBuzzing.store(false, std::memory_order_relaxed);
    previousCircle = false;
    previousCross = false;
    resetDerivAfterDisconnect = true;
    return true;
}

/**
 * @brief Executes one 20 Hz MicroSD enrollment-mode tick: handles CIRCLE/CROSS controls,
 *        drives actuators, logs 5-channel control telemetry, and auto-finalizes at 5 minutes.
 */
void tickDataCollector20Hz() {
    consumePs5ReconnectEvent();
    const uint32_t now = millis();
    const bool connected = ps5.isConnected();

    if (trialActive && sampleSequence >= TARGET_TRIAL_SAMPLES) {
        finalizeTrial();
        return;
    }

    if (!connected) {
        applyFailsafe();
        clearPs5Snapshot();
        previousCircle = false;
        previousCross = false;
        if (trialActive) {
            if (now - trialStartMs >= TRIAL_DURATION_MS) {
                finalizeTrial();
                return;
            }
            const float timestamp_s = static_cast<float>(sampleSequence) * FIXED_DT_SEC;
            writeSample(timestamp_s, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            if (trialActive) {
                sampleSequence++;
                if (sampleSequence >= TARGET_TRIAL_SAMPLES ||
                    (millis() - trialStartMs >= TRIAL_DURATION_MS)) {
                    finalizeTrial();
                }
            }
            previousNormThrottle = 0.0f;
            previousNormSteering = 0.0f;
            resetDerivAfterDisconnect = true;
        }
        return;
    }

    const Ps5Snapshot snap = readPs5Snapshot();
    if (!isPs5SnapshotFresh(snap)) {
        applyFailsafe();
        if (snap.fresh) {
            clearStalePs5Snapshot(snap.lastPacketMs);
        }
        previousCircle = false;
        previousCross = false;
        if (trialActive) {
            if (now - trialStartMs >= TRIAL_DURATION_MS) {
                finalizeTrial();
                return;
            }
            // Keep the 20 Hz CSV timebase contiguous with neutral failsafe rows while awaiting first HID report
            const float timestamp_s = static_cast<float>(sampleSequence) * FIXED_DT_SEC;
            writeSample(timestamp_s, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            if (trialActive) {
                sampleSequence++;
                if (sampleSequence >= TARGET_TRIAL_SAMPLES ||
                    (millis() - trialStartMs >= TRIAL_DURATION_MS)) {
                    finalizeTrial();
                }
            }
            previousNormThrottle = 0.0f;
            previousNormSteering = 0.0f;
            resetDerivAfterDisconnect = true;
        }
        return;
    }

    const bool circle = snap.circle;
    const bool cross  = snap.cross;

    if (!trialActive) {
        if (circle && !previousCircle) {
            previousCircle = circle;
            previousCross = cross;
            startTrial();
            return;
        }
    } else {
        if (cross && !previousCross) {
            previousCircle = circle;
            previousCross = cross;
            cancelTrialEarly(false);
            return;
        }
    }
    previousCircle = circle;
    previousCross = cross;

    float normThrottle = 0.0f, normBrake = 0.0f, normSteering = 0.0f;
    normalizeControlsFromSnapshot(snap, normThrottle, normBrake, normSteering);
    driveVehicleActuators(normThrottle, normBrake, normSteering, false);

    float dThrottle = 0.0f, dSteering = 0.0f;
    if (trialActive && sampleSequence > 0 && !resetDerivAfterDisconnect) {
        dThrottle = (normThrottle - previousNormThrottle) / FIXED_DT_SEC;
        dSteering = (normSteering - previousNormSteering) / FIXED_DT_SEC;
    }
    resetDerivAfterDisconnect = false;
    if (trialActive) {
        const float timestamp_s = static_cast<float>(sampleSequence) * FIXED_DT_SEC;
        writeSample(timestamp_s, normThrottle, normBrake, normSteering, dThrottle, dSteering);
        if (trialActive) {
            sampleSequence++;
            if (sampleSequence >= TARGET_TRIAL_SAMPLES ||
                (millis() - trialStartMs >= TRIAL_DURATION_MS)) {
                finalizeTrial();
            }
        }
    }
    previousNormThrottle = normThrottle;
    previousNormSteering = normSteering;
}

#endif // !DATA_COLLECTION_MODE

} // namespace

// ============================================================================
// ARDUINO SETUP
// ============================================================================
/**
 * @brief Initializes Serial diagnostics, PWM actuators (steering + ESC neutral arming),
 *        operating mode subsystems (TinyML Guard or MicroSD Collector), and PS5 Bluetooth.
 */
void setup() {
    Serial.begin(115200);
    delay(500);

    pinMode(BUZZER_PIN, OUTPUT);
    digitalWrite(BUZZER_PIN, LOW);

    // Reserve ESP32 hardware PWM timers for Steering Servo and ESC
    ESP32PWM::allocateTimer(0);
    ESP32PWM::allocateTimer(1);
    ESP32PWM::allocateTimer(2);
    ESP32PWM::allocateTimer(3);

    steeringServo.setPeriodHertz(50);
    steeringServo.attach(STEERING_SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
    esc.setPeriodHertz(50);
    esc.attach(ESC_PIN, ESC_MIN_US, ESC_MAX_US);
    applyFailsafe();

    Serial.println("\n================================================================");
    Serial.println("=== DrivePrint Cyber-Physical Biometric Vehicle System (ESP32) ===");
    Serial.println("================================================================");
    const esp_reset_reason_t rstReason = esp_reset_reason();
    Serial.printf("[SYS] Boot Reset Reason: %s\n", resetReasonToString(rstReason));
    if (rstReason == ESP_RST_BROWNOUT) {
        Serial.println("[SYS] WARNING: Previous reboot was caused by a voltage brownout!");
    }
    Serial.printf("[SERVO] Steering Endpoints: [%d..%d] deg (Center: %d)\n",
                  STEERING_MIN_DEG, STEERING_MAX_DEG, STEERING_CENTER_DEG);
    Serial.println("[ESC] Arming ESC at neutral (1500 us) for 2 seconds...");
    delay(2000);

#if !DATA_COLLECTION_MODE
    biometricGuard.begin(GUARD_CUSTOM_THRESHOLD);
    g_buzzerMutex = xSemaphoreCreateMutex();
    if (g_buzzerMutex == nullptr) {
        Serial.println("[SYS] ERROR: Failed to allocate buzzer mutex!");
    } else if (xTaskCreatePinnedToCore(alarmBuzzerTask, "AlarmBuzzer", 2048, nullptr, 1, nullptr, 0) != pdPASS) {
        Serial.println("[SYS] ERROR: Failed to start background alarm buzzer task!");
    }

    Serial.println("[MODE] >>> LIVE BIOMETRIC TINYML GUARD ACTIVE <<<");
    Serial.printf("  - Authorized Owner      : %s\n", DrivePrintWeights::AUTHORIZED_DRIVER);
    Serial.printf("  - Decision Threshold    : %.2f\n", biometricGuard.threshold());
    Serial.printf("  - Alarm Trigger Streak  : %u consecutive windows (%.1f seconds)\n",
                  GUARD_ALARM_CONSECUTIVE_WINDOWS,
                  GUARD_ALARM_CONSECUTIVE_WINDOWS * 0.5f);
    Serial.printf("  - Motor Lock on Alarm   : %s\n",
                  GUARD_DISABLE_MOTOR_ON_ALARM ? "ENABLED" : "DISABLED (Buzzer Only)");
#ifdef DRIVEPRINT_BENCHMARK_MODE
    benchInitFreeSramBytes = benchFreeInternalSramBytes();
    resetBenchmarkRun();
    Serial.println("\n================================================================");
    Serial.println("=== DrivePrint ESP32-WROVER Production-Exact Benchmark Mode ===");
    Serial.println("================================================================");
    Serial.printf("[BENCH] CPU Clock        : %lu MHz\n", static_cast<unsigned long>(getCpuFrequencyMhz()));
    Serial.printf("[BENCH] Target Windows   : %u active windows (%.1f s; last %u with Core 0 safeBeep ON)\n",
                  BENCH_TARGET_WINDOWS,
                  BENCH_TARGET_WINDOWS * 0.5f,
                  BENCH_BUZZER_STRESS_WINDOWS);
    Serial.printf("[BENCH] Model Footprint  : %lu params (%lu Scaler + %lu MLP) = %lu B (%.2f KiB)\n",
                  static_cast<unsigned long>(kBenchTotalModelParams),
                  static_cast<unsigned long>(kBenchScalerParams),
                  static_cast<unsigned long>(kBenchMlpParams),
                  static_cast<unsigned long>(kBenchTotalModelBytes),
                  static_cast<double>(kBenchTotalModelBytes) / 1024.0);
    Serial.printf("[BENCH] Static Guard Obj : %lu B\n", static_cast<unsigned long>(sizeof(DrivePrintBiometricGuard)));
    Serial.printf("[BENCH] Free SRAM (init) : %.1f KiB (%lu B)\n",
                  static_cast<double>(benchInitFreeSramBytes) / 1024.0,
                  static_cast<unsigned long>(benchInitFreeSramBytes));
    Serial.printf("[BENCH] Motor Output     : %s\n", ENABLE_MOTOR_OUTPUT ? "ENABLED" : "DISABLED (Desk Safe)");
    Serial.println("[BENCH] Turn on your PS5 DualSense controller and move sticks/triggers continuously!");
#endif
#else
    if (!SD_MMC.begin(SD_MOUNT_POINT, true, false)) {
        Serial.println("[SD] ERROR: Failed to mount MicroSD card!");
        beepError();
    } else {
        sdReady = initializeSdHierarchy();
        Serial.printf("[SD] Mounted successfully (Hierarchy ready = %s)\n", sdReady ? "YES" : "NO");
        if (!sdReady) {
            Serial.println("[SD] ERROR: Failed to initialize /Data directory hierarchy!");
            beepError();
        }
    }
    Serial.println("[MODE] >>> 5-MINUTE 20 Hz SD DATA COLLECTOR ACTIVE <<<");
    Serial.printf("  - Driver: %s | Authorized: %d | Track: %c | Set: %s\n",
                  safeDriverName(), SESSION_IS_AUTHORIZED ? 1 : 0, normalizedTrackChar(), SESSION_SET_TYPE);
    Serial.println("  - Press CIRCLE to start 5-minute recording, CROSS (X) to stop early.");
#endif

    Serial.printf("[PS5] Waiting for PlayStation controller (%s)...\n", PS5_CONTROLLER_MAC);
    if (strcmp(PS5_CONTROLLER_MAC, "00:00:00:00:00:00") == 0) {
        Serial.println("[PS5] WARNING: Placeholder MAC configured; override PS5_CONTROLLER_MAC in LocalConfig.h.");
    }
    clearPs5Snapshot();
    ps5.attachOnConnect(onPs5ConnectedEvent);
    ps5.attach(onPs5PacketEvent);
    if (!ps5.begin(PS5_CONTROLLER_MAC)) {
        Serial.println("[PS5] ERROR: Bluetooth initialization or PS5_CONTROLLER_MAC parsing failed!");
    }
    lastSampleMs = millis();
}

// ============================================================================
// ARDUINO MAIN LOOP
// ============================================================================
/**
 * @brief Monitors PlayStation Bluetooth connection transitions, emits periodic status
 *        heartbeats in collector mode, and dispatches deterministic 20 Hz control ticks.
 */
void loop() {
    uint32_t now = millis();

    // Monitor Bluetooth controller connection transitions and missed brief reconnects
    static bool wasConnected = false;
    const bool reconnected = consumePs5ReconnectEvent();
    const bool currentConnected = ps5.isConnected();
    if (currentConnected && !wasConnected) {
        wasConnected = true;
        // Hold neutral failsafe until Core 0 delivers a fresh post-reconnect HID report
        // (avoid discarding a fresh report if onPs5ConnectedEvent already completed).
        if (!reconnected) {
            clearPs5Snapshot();
        }
        applyFailsafe();
        Serial.println("\n[PS5] >>> CONTROLLER CONNECTED! <<<");
#if !DATA_COLLECTION_MODE
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
        playToneLocked(1800, 120);
        // Refresh both `lastSampleMs` and `now` after blocking beep to prevent unsigned underflow
        lastSampleMs = millis();
        now = lastSampleMs;
#else
        // Avoid blocking the deterministic 20 Hz CSV timebase during an active 5-minute trial
        if (!trialActive) {
            safeBeep(1800, 120);
            lastSampleMs = millis();
            now = lastSampleMs;
        }
#endif
    } else if (!currentConnected && wasConnected) {
        wasConnected = false;
        // Engage motor/steering failsafe immediately BEFORE any Serial print or blocking beep
        applyFailsafe();
        clearPs5Snapshot();
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
#if !DATA_COLLECTION_MODE
        // Immediately reset guard state and button edge tracker so reconnect starts cleanly
        biometricGuard.reset();
        hasPreviousSample = false;
        previousTriangle = false;
#else
        // Reset button edge trackers and suppress reconnect derivative spikes
        previousCircle = false;
        previousCross = false;
        resetDerivAfterDisconnect = true;
#endif
        Serial.println("\n[PS5] >>> CONTROLLER DISCONNECTED! Failsafe Active. <<<");
#if !DATA_COLLECTION_MODE
        playToneLocked(600, 180);
        // Refresh both `lastSampleMs` and `now` after blocking beep to prevent unsigned underflow
        lastSampleMs = millis();
        now = lastSampleMs;
#else
        // Avoid blocking the deterministic 20 Hz CSV timebase during an active 5-minute trial
        if (!trialActive) {
            safeBeep(600, 180);
            lastSampleMs = millis();
            now = lastSampleMs;
        }
#endif
    }

#if DATA_COLLECTION_MODE
    // Periodic Serial status heartbeat during standby and active 5-minute recording
    static uint32_t lastStatusMs = 0;
    if (trialActive && (now - lastStatusMs >= 2000UL)) {
        lastStatusMs = now;
        const uint32_t elapsedSec = (now - trialStartMs) / 1000UL;
        Serial.printf("[REC ACTIVE] %s | Track %c (%s) | %lu / 300 s | Samples: %lu / %lu\n",
                      safeDriverName(), normalizedTrackChar(), SESSION_SET_TYPE,
                      static_cast<unsigned long>(elapsedSec),
                      static_cast<unsigned long>(sampleSequence),
                      static_cast<unsigned long>(TARGET_TRIAL_SAMPLES));
    } else if (!trialActive && currentConnected && (now - lastStatusMs >= 3000UL)) {
        lastStatusMs = now;
        Serial.printf("[COLLECTOR STANDBY] Ready (%s, Track %c, %s) — Press CIRCLE on PS5 to start 5-min recording!\n",
                      safeDriverName(), normalizedTrackChar(), SESSION_SET_TYPE);
    }
#endif

    // Deterministic non-drifting 20 Hz (50 ms) real-time control & telemetry tick
    if (now - lastSampleMs >= SAMPLE_INTERVAL_MS) {
        lastSampleMs += SAMPLE_INTERVAL_MS;
        if (now - lastSampleMs > SAMPLE_INTERVAL_MS) {
            lastSampleMs = now;
        }
#if !DATA_COLLECTION_MODE
        tickLiveGuard20Hz();
#else
        tickDataCollector20Hz();
#endif
    }

    const bool liveConnected = ps5.isConnected();
    const Ps5Snapshot loopSnap = readPs5Snapshot();
    if (!liveConnected || !isPs5SnapshotFresh(loopSnap)) {
        applyFailsafe();
        if (!liveConnected) {
            clearPs5Snapshot();
        } else if (loopSnap.fresh) {
            clearStalePs5Snapshot(loopSnap.lastPacketMs);
        }
#if !DATA_COLLECTION_MODE
        g_alarmBuzzing.store(false, std::memory_order_relaxed);
        biometricGuard.reset();
        hasPreviousSample = false;
        previousTriangle = false;
#else
        previousCircle = false;
        previousCross = false;
        resetDerivAfterDisconnect = true;
#endif
    }

    delay(1);
}
