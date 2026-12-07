#pragma once

/**
 * @file Config.h
 * @brief Hardware pinout, operating mode selector, and safety limits for the
 *        DrivePrint ESP32-WROVER continuous driver authentication vehicle.
 *
 * Machine-local settings (such as a personal PlayStation DualSense Bluetooth MAC
 * address or driver identifier) may be placed in `firmware/include/LocalConfig.h`,
 * which is intentionally excluded by `.gitignore` so personal hardware identifiers
 * are never committed to version control.
 */

#include <stdint.h>

#if __has_include("LocalConfig.h")
#include "LocalConfig.h"
#endif

// ============================================================================
// SYSTEM OPERATION MODE (SET TO true OR false)
// ============================================================================
// true  = 5-Minute 20 Hz MicroSD Data Collection Mode (press CIRCLE on PS5 to start)
// false = Real-Time Biometric TinyML Guard Mode (runs neural network & buzzer alarm)
#ifndef DATA_COLLECTION_MODE
#define DATA_COLLECTION_MODE             true
#endif


// ============================================================================
// REAL-TIME BIOMETRIC GUARD SETTINGS (USED WHEN DATA_COLLECTION_MODE == false)
// ============================================================================
// Consecutive 0.5 s active evaluations below threshold required to trigger alarm:
// (8 consecutive windows * 0.5 s stride = 4.0 seconds of sustained unauthorized driving)
#define GUARD_ALARM_CONSECUTIVE_WINDOWS  8U

// Custom threshold override (-1.0f = use frozen calibrated threshold in DrivePrintModelWeights.h):
#define GUARD_CUSTOM_THRESHOLD          -1.0f

// Optional active immobilization: when true, locks ESC motor to neutral while alarm is active:
#define GUARD_DISABLE_MOTOR_ON_ALARM     false


// ============================================================================
// DATA COLLECTION SESSION SETTINGS (USED WHEN DATA_COLLECTION_MODE == true)
// ============================================================================
// 1) Driver identifier written to CSV rows and output filename (override in LocalConfig.h):
#ifndef SESSION_DRIVER_NAME
#define SESSION_DRIVER_NAME              "Owner"
#endif

// 2) Ground-truth authorization label (1 = Authorized Owner, 0 = Unauthorized Driver):
#ifndef SESSION_IS_AUTHORIZED
#define SESSION_IS_AUTHORIZED            1
#endif

// 3) Experimental driving track ('A', 'B', or 'U'):
#ifndef SESSION_TRACK
#define SESSION_TRACK                    'A'
#endif

// 4) Evaluation split type ("closed" for seen drivers, "open" for unseen impostors):
#ifndef SESSION_SET_TYPE
#define SESSION_SET_TYPE                 "closed"
#endif


// ============================================================================
// BLUETOOTH & PLAYSTATION DUALSENSE CONTROLLER CONFIGURATION
// ============================================================================
// Override with your controller's Bluetooth MAC address inside LocalConfig.h:
#ifndef PS5_CONTROLLER_MAC
#define PS5_CONTROLLER_MAC               "00:00:00:00:00:00"
#endif


// ============================================================================
// ESP32-WROVER GPIO PIN ASSIGNMENTS
// ============================================================================
#define STEERING_SERVO_PIN               25  // Output: 50 Hz PWM signal for steering servo
#define ESC_PIN                          26  // Output: 50 Hz PWM signal for motor ESC
#define BUZZER_PIN                       32  // Output: Passive piezo buzzer (FreeRTOS Core 0 tone)


// ============================================================================
// SAMPLING RATE & 5-MINUTE TRIAL DURATION (MATCHES 20 Hz PYTHON PIPELINE)
// ============================================================================
#define SAMPLE_INTERVAL_MS               50UL      // 50 ms = strict 20.0 Hz sampling period
#define TRIAL_DURATION_MS                300000UL  // 5 minutes = 300,000 ms (6,000 samples @ 20 Hz)


// ============================================================================
// MICROSD STORAGE STRUCTURE (MATCHES firmware/Data & sim/Data HIERARCHY)
// ============================================================================
#define SD_MOUNT_POINT                   "/sdcard"
#define SD_DATA_ROOT                     "/Data"
#define SD_FLUSH_EVERY_N_SAMPLES         10U       // Flush CSV buffer every 10 samples (500 ms)


// ============================================================================
// ACTUATOR & PWM SAFETY LIMITS
// ============================================================================
#define STEERING_MIN_DEG                 0         // Full-left steering servo angle (deg)
#define STEERING_MAX_DEG                 180       // Full-right steering servo angle (deg)
#define STEERING_CENTER_DEG              90        // Neutral straight-ahead steering angle (deg)

#define SERVO_MIN_US                     1000      // Minimum safe servo pulse width (us)
#define SERVO_MAX_US                     2000      // Maximum safe servo pulse width (us)

#define ESC_MIN_US                       1000      // Full brake / reverse ESC pulse width (us)
#define ESC_NEUTRAL_US                   1500      // Neutral stop ESC pulse width (us)
#define ESC_MAX_US                       2000      // Full forward throttle ESC pulse width (us)
#define ESC_FAILSAFE_US                  ESC_NEUTRAL_US

#define ENABLE_MOTOR_OUTPUT              true
