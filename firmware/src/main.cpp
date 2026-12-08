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
#include <FS.h>
#include <SD_MMC.h>
#include <ESP32Servo.h>
#include <ps5Controller.h>
#include <ctype.h>
#include <string.h>
#include "Config.h"

#if !DATA_COLLECTION_MODE
#include "DrivePrintTinyML.h"
#endif

namespace {

// ============================================================================
// SHARED HARDWARE OBJECTS & TIMING CONSTANTS
// ============================================================================
Servo steeringServo;
Servo esc;

uint32_t lastSampleMs = 0;
bool hasPreviousSample = false;
float previousNormSteering = 0.0f;
float previousNormThrottle = 0.0f;

constexpr float FIXED_DT_SEC = static_cast<float>(SAMPLE_INTERVAL_MS) / 1000.0f; // 0.05 s (20 Hz)
constexpr uint32_t TARGET_TRIAL_SAMPLES = TRIAL_DURATION_MS / SAMPLE_INTERVAL_MS; // 6,000 samples

// ============================================================================
// PASSIVE BUZZER DRIVER & NON-BLOCKING BACKGROUND ALARM TASK
// ============================================================================
volatile bool g_alarmBuzzing = false;

/**
 * @brief Generates a square-wave tone on a passive piezo buzzer without consuming
 *        ESP32 hardware LEDC timers reserved by `ESP32Servo` for Steering & ESC PWM.
 */
void safeBeep(uint32_t freqHz, uint32_t durationMs) {
    if (freqHz == 0 || durationMs == 0) return;
    const uint32_t periodUs = 1000000UL / freqHz;
    const uint32_t halfPeriodUs = periodUs / 2;
    const uint32_t cycles = (durationMs * 1000UL) / periodUs;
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
        if (g_alarmBuzzing) {
            safeBeep(2700, 150);
            vTaskDelay(pdMS_TO_TICKS(120));
        } else {
            digitalWrite(BUZZER_PIN, LOW);
            vTaskDelay(pdMS_TO_TICKS(40));
        }
    }
}
#endif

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
    if (fabsf(throttlePercent) < 1.0f) {
        return ESC_NEUTRAL_US;
    }
    throttlePercent = constrain(throttlePercent, -100.0f, 100.0f);
    if (throttlePercent >= 0.0f) {
        return ESC_NEUTRAL_US + static_cast<int>((ESC_MAX_US - ESC_NEUTRAL_US) * throttlePercent / 100.0f);
    }
    return ESC_NEUTRAL_US + static_cast<int>((ESC_NEUTRAL_US - ESC_MIN_US) * throttlePercent / 100.0f);
}

/**
 * @brief Reads PlayStation DualSense analog triggers and left stick, applying deadband
 *        filtering and symmetric normalization to match Forza ranges:
 *        throttle [0..1], brake [0..1], steering [-1..1].
 */
void readNormalizedControls(float& outThrottle, float& outBrake, float& outSteering) {
    const int rawLx = ps5.LStickX();   // Signed int8 range: [-128 .. +127]
    const int rawR2 = ps5.R2Value();   // Unsigned uint8 range: [0 .. 255]
    const int rawL2 = ps5.L2Value();   // Unsigned uint8 range: [0 .. 255]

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
 * @brief Drives physical steering servo and ESC motor outputs (honoring safety & alarm locks).
 */
void driveVehicleActuators(float normThrottle, float normBrake, float normSteering, bool immobilizeMotor = false) {
    const int steeringDeg = constrain(
        static_cast<int>(roundf(STEERING_CENTER_DEG + normSteering * (STEERING_MAX_DEG - STEERING_CENTER_DEG))),
        STEERING_MIN_DEG,
        STEERING_MAX_DEG);

    const float netThrottlePercent = (normThrottle - normBrake) * 100.0f;
    const int escPulseUs = throttleToPulse(netThrottlePercent);

    steeringServo.write(steeringDeg);
    if (!ENABLE_MOTOR_OUTPUT || immobilizeMotor) {
        esc.writeMicroseconds(ESC_FAILSAFE_US);
    } else {
        esc.writeMicroseconds(escPulseUs);
    }
}

// ============================================================================
// MODE A: REAL-TIME BIOMETRIC TINYML GUARD ENGINE (DATA_COLLECTION_MODE == false)
// ============================================================================
#if !DATA_COLLECTION_MODE

DrivePrintBiometricGuard biometricGuard;
bool previousTriangle = false;

/**
 * @brief Executes one 20 Hz real-time biometric guard cycle: reads PlayStation inputs,
 *        computes first-order derivatives, evaluates the TinyML window every 0.5 s,
 *        updates buzzer alarm state, and actuates steering/ESC outputs.
 */
void tickLiveGuard20Hz() {
    const bool connected = ps5.isConnected();
    const bool triangle = connected && ps5.Triangle();

    // Triangle button manually resets guard state, derivative history, and active alarm
    if (triangle && !previousTriangle) {
        biometricGuard.reset();
        g_alarmBuzzing = false;
        hasPreviousSample = false;
        Serial.println("[GUARD] Manual state reset via Triangle button.");
    }
    previousTriangle = triangle;

    if (!connected) {
        applyFailsafe();
        g_alarmBuzzing = false;
        hasPreviousSample = false;
        biometricGuard.reset();
        return;
    }

    float normThrottle = 0.0f, normBrake = 0.0f, normSteering = 0.0f;
    readNormalizedControls(normThrottle, normBrake, normSteering);

    float dThrottle = 0.0f, dSteering = 0.0f;
    if (hasPreviousSample) {
        dThrottle = (normThrottle - previousNormThrottle) / FIXED_DT_SEC;
        dSteering = (normSteering - previousNormSteering) / FIXED_DT_SEC;
    } else {
        hasPreviousSample = true;
    }
    previousNormThrottle = normThrottle;
    previousNormSteering = normSteering;

    // Push 20 Hz sample into TinyML circular window (evaluates every 0.5s = 10 samples)
    const GuardEvaluationResult res = biometricGuard.pushSample(
        normThrottle, normBrake, normSteering, dThrottle, dSteering);

    const bool alarmActive = (res.state == GuardState::ALARM);
    g_alarmBuzzing = alarmActive;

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
uint32_t trialStartMs = 0;
String trialPath;
bool previousCircle = false;
bool previousCross = false;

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

/** @brief Ensures `path` exists on MicroSD, creating the directory if missing. */
bool ensureDirectoryExists(const char* path) {
    if (SD_MMC.exists(path)) return true;
    return SD_MMC.mkdir(path);
}

/**
 * @brief Creates the structured split directory tree on the MicroSD card if not yet present.
 */
bool initializeSdHierarchy() {
    bool ok = true;
    ok &= ensureDirectoryExists(SD_DATA_ROOT);
    ok &= ensureDirectoryExists(SD_DATA_ROOT "/Training Data");
    ok &= ensureDirectoryExists(SD_DATA_ROOT "/eval Data");
    ok &= ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Authorized_U_data");
    ok &= ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Closed Set");
    ok &= ensureDirectoryExists(SD_DATA_ROOT "/eval Data/Open Set");
    return ok;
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
    if (!dir || !dir.isDirectory()) return 0;

    char prefix[96];
    snprintf(prefix, sizeof(prefix), "driveprint_%s_Track%c_Run", driverName, track);
    const size_t prefixLen = strlen(prefix);

    File entry = dir.openNextFile();
    while (entry) {
        if (!entry.isDirectory()) {
            const char* rawName = entry.name();
            const char* baseName = strrchr(rawName, '/');
            baseName = baseName ? (baseName + 1) : rawName;
            if (strncasecmp(baseName, prefix, prefixLen) == 0) {
                unsigned long parsedRun = 0;
                if (sscanf(baseName + prefixLen, "%lu", &parsedRun) == 1 && parsedRun > maxRun) {
                    maxRun = static_cast<uint32_t>(parsedRun);
                }
            }
        }
        entry.close();
        entry = dir.openNextFile();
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

    if (SESSION_IS_AUTHORIZED == 1) {
        uint32_t highest = findMaxAuthorizedRunInDir(SD_DATA_ROOT "/Training Data", SESSION_DRIVER_NAME, track);
        uint32_t highestU = findMaxAuthorizedRunInDir(SD_DATA_ROOT "/eval Data/Authorized_U_data", SESSION_DRIVER_NAME, track);
        if (highestU > highest) highest = highestU;

        outRunNumber = highest + 1;
        char pathBuf[192];
        snprintf(pathBuf, sizeof(pathBuf), "%s/driveprint_%s_Track%c_Run%lu.csv",
                 targetDir.c_str(), SESSION_DRIVER_NAME, track, static_cast<unsigned long>(outRunNumber));
        return String(pathBuf);
    } else {
        outRunNumber = 1;
        char baseBuf[160];
        snprintf(baseBuf, sizeof(baseBuf), "%s/driveprint_%s_Track%c",
                 targetDir.c_str(), SESSION_DRIVER_NAME, track);

        String candidate = String(baseBuf) + ".csv";
        uint32_t suffix = 2;
        while (SD_MMC.exists(candidate.c_str())) {
            candidate = String(baseBuf) + "_" + String(suffix) + ".csv";
            outRunNumber = suffix;
            suffix++;
        }
        return candidate;
    }
}

/**
 * @brief Flushes and closes a completed 5-minute recording, engages neutral failsafe,
 *        and plays the 4-tone completion chime.
 */
void finalizeTrial() {
    if (!trialActive) return;
    const uint32_t elapsedSec = (millis() - trialStartMs) / 1000UL;
    if (trialFile) {
        trialFile.flush();
        trialFile.close();
    }
    trialActive = false;
    applyFailsafe();
    beepTrialComplete();
    lastSampleMs = millis();
    Serial.printf("\n[TRIAL COMPLETE] 5-minute recording (%lu s, %lu samples) saved to: %s\n",
                  static_cast<unsigned long>(elapsedSec),
                  static_cast<unsigned long>(sampleSequence),
                  trialPath.c_str());
}

/**
 * @brief Safely stops an active recording early (via CROSS button or SD write error)
 *        and renames the file with an `_under5min_<MM>m<SS>s.csv` tag.
 */
void cancelTrialEarly() {
    if (!trialActive) return;
    const uint32_t elapsedSec = (millis() - trialStartMs) / 1000UL;
    if (trialFile) {
        trialFile.flush();
        trialFile.close();
    }
    trialActive = false;
    applyFailsafe();

    String newPath = trialPath;
    if (newPath.endsWith(".csv")) {
        newPath = newPath.substring(0, newPath.length() - 4);
    }
    char suffix[48];
    snprintf(suffix, sizeof(suffix), "_under5min_%02lum%02lus.csv",
             static_cast<unsigned long>(elapsedSec / 60),
             static_cast<unsigned long>(elapsedSec % 60));
    newPath += String(suffix);
    if (SD_MMC.rename(trialPath.c_str(), newPath.c_str())) {
        trialPath = newPath;
    }
    beepError();
    lastSampleMs = millis();
    Serial.printf("\n[TRIAL STOPPED EARLY] Preserved (%lu s) as: %s\n",
                  static_cast<unsigned long>(elapsedSec), trialPath.c_str());
}

/**
 * @brief Opens a new CSV file on MicroSD, plays the start chime, and synchronizes
 *        the 20 Hz timer so Sample 0 starts cleanly after the chime finishes.
 */
bool startTrial() {
    if (trialActive) return false;
    if (!sdReady) {
        Serial.println("[SD] ERROR: MicroSD card not ready!");
        beepError();
        lastSampleMs = millis();
        return false;
    }
    trialPath = buildSessionFilePath(currentRunNumber);
    trialFile = SD_MMC.open(trialPath.c_str(), FILE_WRITE);
    if (!trialFile) {
        Serial.printf("[SD] ERROR: Failed to create file: %s\n", trialPath.c_str());
        beepError();
        lastSampleMs = millis();
        return false;
    }
    trialFile.println("timestamp_s,driver_name,is_authorized,track,run_number,throttle,brake,steering,d_throttle,d_steering");
    trialFile.flush();

    // Play start confirmation chime BEFORE resetting hardware sample clock to avoid initial tick skew
    beepTrialStarted();

    sampleSequence = 0;
    samplesSinceFlush = 0;
    previousNormThrottle = 0.0f;
    previousNormSteering = 0.0f;
    trialStartMs = millis();
    lastSampleMs = trialStartMs;
    trialActive = true;

    Serial.printf("\n[TRIAL STARTED] File: %s\n", trialPath.c_str());
    return true;
}

/**
 * @brief Appends a single 20 Hz telemetry row to the active MicroSD CSV and flushes periodically.
 */
void writeSample(float timestamp_s, float throttle, float brake, float steering,
                 float dThrottle, float dSteering) {
    if (!trialActive || !trialFile) return;
    const size_t written = trialFile.printf(
        "%.3f,%s,%d,%c,%lu,%.4f,%.4f,%.4f,%.4f,%.4f\n",
        timestamp_s,
        SESSION_DRIVER_NAME,
        SESSION_IS_AUTHORIZED ? 1 : 0,
        normalizedTrackChar(),
        static_cast<unsigned long>(currentRunNumber),
        throttle, brake, steering, dThrottle, dSteering);

    if (written == 0) {
        cancelTrialEarly();
        sdReady = false;
        return;
    }
    if (++samplesSinceFlush >= SD_FLUSH_EVERY_N_SAMPLES) {
        trialFile.flush();
        samplesSinceFlush = 0;
    }
}

/**
 * @brief Executes one 20 Hz MicroSD enrollment-mode tick: handles CIRCLE/CROSS controls,
 *        drives actuators, logs 5-channel control telemetry, and auto-finalizes at 5 minutes.
 */
void tickDataCollector20Hz() {
    const uint32_t now = millis();
    const bool connected = ps5.isConnected();
    const bool circle = connected && ps5.Circle();
    const bool cross  = connected && ps5.Cross();

    if (!trialActive) {
        if (circle && !previousCircle) {
            previousCircle = circle;
            previousCross = cross;
            startTrial();
            return;
        }
    } else {
        if (sampleSequence >= TARGET_TRIAL_SAMPLES || (now - trialStartMs >= TRIAL_DURATION_MS)) {
            finalizeTrial();
            previousCircle = circle;
            previousCross = cross;
            return;
        }
        if (cross && !previousCross) {
            cancelTrialEarly();
            previousCircle = circle;
            previousCross = cross;
            return;
        }
    }
    previousCircle = circle;
    previousCross = cross;

    if (!connected) {
        applyFailsafe();
        if (trialActive) {
            const float timestamp_s = static_cast<float>(sampleSequence) * FIXED_DT_SEC;
            writeSample(timestamp_s, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            sampleSequence++;
            previousNormThrottle = 0.0f;
            previousNormSteering = 0.0f;
        }
        return;
    }

    float normThrottle = 0.0f, normBrake = 0.0f, normSteering = 0.0f;
    readNormalizedControls(normThrottle, normBrake, normSteering);
    driveVehicleActuators(normThrottle, normBrake, normSteering, false);

    float dThrottle = 0.0f, dSteering = 0.0f;
    if (trialActive && sampleSequence > 0) {
        dThrottle = (normThrottle - previousNormThrottle) / FIXED_DT_SEC;
        dSteering = (normSteering - previousNormSteering) / FIXED_DT_SEC;
    }
    if (trialActive) {
        const float timestamp_s = static_cast<float>(sampleSequence) * FIXED_DT_SEC;
        writeSample(timestamp_s, normThrottle, normBrake, normSteering, dThrottle, dSteering);
        sampleSequence++;
        if (sampleSequence >= TARGET_TRIAL_SAMPLES) {
            finalizeTrial();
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
    Serial.println("[ESC] Arming ESC at neutral (1500 us) for 2 seconds...");
    delay(2000);

#if !DATA_COLLECTION_MODE
    biometricGuard.begin(GUARD_CUSTOM_THRESHOLD);
    xTaskCreatePinnedToCore(alarmBuzzerTask, "AlarmBuzzer", 2048, nullptr, 1, nullptr, 0);

    Serial.println("[MODE] >>> LIVE BIOMETRIC TINYML GUARD ACTIVE <<<");
    Serial.printf("  - Authorized Owner      : %s\n", DrivePrintWeights::AUTHORIZED_DRIVER);
    Serial.printf("  - Decision Threshold    : %.2f\n", biometricGuard.threshold());
    Serial.printf("  - Alarm Trigger Streak  : %u consecutive windows (%.1f seconds)\n",
                  GUARD_ALARM_CONSECUTIVE_WINDOWS,
                  GUARD_ALARM_CONSECUTIVE_WINDOWS * 0.5f);
    Serial.printf("  - Motor Lock on Alarm   : %s\n",
                  GUARD_DISABLE_MOTOR_ON_ALARM ? "ENABLED" : "DISABLED (Buzzer Only)");
#else
    if (!SD_MMC.begin(SD_MOUNT_POINT, true, false)) {
        Serial.println("[SD] ERROR: Failed to mount MicroSD card!");
        beepError();
    } else {
        sdReady = initializeSdHierarchy();
        Serial.printf("[SD] Mounted successfully (Hierarchy ready = %s)\n", sdReady ? "YES" : "NO");
    }
    Serial.println("[MODE] >>> 5-MINUTE 20 Hz SD DATA COLLECTOR ACTIVE <<<");
    Serial.printf("  - Driver: %s | Authorized: %d | Track: %c | Set: %s\n",
                  SESSION_DRIVER_NAME, SESSION_IS_AUTHORIZED ? 1 : 0, normalizedTrackChar(), SESSION_SET_TYPE);
    Serial.println("  - Press CIRCLE to start 5-minute recording, CROSS (X) to stop early.");
#endif

    Serial.printf("[PS5] Waiting for PlayStation controller (%s)...\n", PS5_CONTROLLER_MAC);
    ps5.begin(PS5_CONTROLLER_MAC);
    lastSampleMs = millis();
}

// ============================================================================
// ARDUINO MAIN LOOP
// ============================================================================
void loop() {
    const uint32_t now = millis();

    // Monitor Bluetooth controller connection transitions
    static bool wasConnected = false;
    const bool currentConnected = ps5.isConnected();
    if (currentConnected && !wasConnected) {
        wasConnected = true;
        Serial.println("\n[PS5] >>> CONTROLLER CONNECTED! <<<");
        safeBeep(1800, 120);
        lastSampleMs = millis();
    } else if (!currentConnected && wasConnected) {
        wasConnected = false;
        Serial.println("\n[PS5] >>> CONTROLLER DISCONNECTED! Failsafe Active. <<<");
        g_alarmBuzzing = false;
        safeBeep(600, 180);
        applyFailsafe();
        lastSampleMs = millis();
    }

#if DATA_COLLECTION_MODE
    // Periodic Serial status heartbeat during standby and active 5-minute recording
    static uint32_t lastStatusMs = 0;
    if (trialActive && (now - lastStatusMs >= 2000UL)) {
        lastStatusMs = now;
        const uint32_t elapsedSec = (now - trialStartMs) / 1000UL;
        Serial.printf("[REC ACTIVE] %s | Track %c (%s) | %lu / 300 s | Samples: %lu / %lu\n",
                      SESSION_DRIVER_NAME, normalizedTrackChar(), SESSION_SET_TYPE,
                      static_cast<unsigned long>(elapsedSec),
                      static_cast<unsigned long>(sampleSequence),
                      static_cast<unsigned long>(TARGET_TRIAL_SAMPLES));
    } else if (!trialActive && currentConnected && (now - lastStatusMs >= 3000UL)) {
        lastStatusMs = now;
        Serial.printf("[COLLECTOR STANDBY] Ready (%s, Track %c, %s) — Press CIRCLE on PS5 to start 5-min recording!\n",
                      SESSION_DRIVER_NAME, normalizedTrackChar(), SESSION_SET_TYPE);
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

    if (!currentConnected) {
        applyFailsafe();
    }

    delay(1);
}
