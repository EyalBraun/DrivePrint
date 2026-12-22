#pragma once

/**
 * @file DrivePrintTinyML.h
 * @brief Self-contained embedded C++17 Behavioral Biometric Inference Engine for ESP32.
 *
 * Mirrors `sim/train_model.py` and `sim/live_guard.py` 1-to-1:
 *  - 40-sample (2.0s @ 20 Hz) circular sliding buffer, evaluated every 10 samples (0.5s).
 *  - Stationary / IDLE window detection (clears 4-window smoother while freezing anomaly
 *    counter and alarm latch so brief parked pauses cannot evade detection).
 *  - Exact extraction of 16 track-invariant behavioral control features (population std
 *    and NumPy-equivalent linear-interpolated 90th percentile).
 *  - Single-precision StandardScaler + 2-hidden-layer MLP (16 -> 32 -> 16 -> 1) forward pass.
 *  - Rolling probability smoothing and symmetric decaying anomaly counter [0, K] with hysteresis.
 */

#include <cmath>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include "Config.h"
#include "DrivePrintModelWeights.h"

// Compile-time invariants ensuring exported weights match embedded feature extraction
static_assert(DrivePrintWeights::INPUT_DIM == 16,
              "DrivePrintWeights::INPUT_DIM must equal 16 behavioral control features.");
static_assert(DrivePrintWeights::HIDDEN1_DIM > 0 && DrivePrintWeights::HIDDEN2_DIM > 0,
              "MLP hidden layer dimensions must be strictly positive.");
static_assert(DrivePrintWeights::CALIBRATED_THRESHOLD > 0.0f &&
              DrivePrintWeights::CALIBRATED_THRESHOLD < 1.0f,
              "CALIBRATED_THRESHOLD must lie strictly inside (0.0f, 1.0f).");
static_assert(sizeof(DrivePrintWeights::SCALER_MEAN) / sizeof(float) == DrivePrintWeights::INPUT_DIM &&
              sizeof(DrivePrintWeights::SCALER_SCALE) / sizeof(float) == DrivePrintWeights::INPUT_DIM &&
              sizeof(DrivePrintWeights::WEIGHTS_L1) / sizeof(float) ==
                  static_cast<size_t>(DrivePrintWeights::INPUT_DIM) * DrivePrintWeights::HIDDEN1_DIM &&
              sizeof(DrivePrintWeights::BIASES_L1) / sizeof(float) == DrivePrintWeights::HIDDEN1_DIM &&
              sizeof(DrivePrintWeights::WEIGHTS_L2) / sizeof(float) ==
                  static_cast<size_t>(DrivePrintWeights::HIDDEN1_DIM) * DrivePrintWeights::HIDDEN2_DIM &&
              sizeof(DrivePrintWeights::BIASES_L2) / sizeof(float) == DrivePrintWeights::HIDDEN2_DIM &&
              sizeof(DrivePrintWeights::WEIGHTS_OUT) / sizeof(float) == DrivePrintWeights::HIDDEN2_DIM &&
              sizeof(DrivePrintWeights::BIASES_OUT) / sizeof(float) == 1U,
              "Exported weight/bias array sizes must match declared layer dimensions.");
static_assert(GUARD_ALARM_CONSECUTIVE_WINDOWS >= 1U,
              "GUARD_ALARM_CONSECUTIVE_WINDOWS must be at least 1.");

/** @brief Finite-state output of the on-device biometric authentication guard. */
enum class GuardState : uint8_t {
    IDLE = 0,
    AUTHORIZED = 1,
    ALARM = 2
};

/** @brief Per-tick result returned by `DrivePrintBiometricGuard::pushSample()`. */
struct GuardEvaluationResult {
    bool evaluated;
    GuardState state;
    float rawProb;
    float smoothProb;
    uint32_t unauthStreak;
};

/**
 * @brief Stateful zero-allocation TinyML biometric authentication engine running
 *        at 20 Hz on the ESP32-WROVER microcontroller.
 */
class DrivePrintBiometricGuard {
public:
    static constexpr int kWindowSize = 40;   // 2.0 seconds @ 20 Hz
    static constexpr int kStrideSize = 10;   // 0.5 seconds @ 20 Hz
    static constexpr int kChannels   = 5;    // [throttle, brake, steering, d_throttle, d_steering]
    static constexpr int kSmoothLen  = 4;    // Rolling probability smoothing buffer length

    /**
     * @brief Initializes the biometric engine with either a custom decision threshold
     *        or the calibrated threshold exported in `DrivePrintModelWeights.h`.
     */
    void begin(float customThreshold = -1.0f) {
        threshold_ = (customThreshold > 0.0f && customThreshold < 1.0f)
            ? customThreshold
            : DrivePrintWeights::CALIBRATED_THRESHOLD;
        reset();
    }

    /**
     * @brief Clears circular sample history, smoothing state, and active alarm streak.
     */
    void reset() {
        head_ = 0;
        count_ = 0;
        samplesSinceEval_ = 0;
        probHead_ = 0;
        probCount_ = 0;
        unauthStreak_ = 0;
        inAlarm_ = false;
        lastRawProb_ = 0.5f;
        lastSmoothProb_ = 0.5f;
        currentState_ = GuardState::IDLE;
    }

    /** @brief Returns the active decision threshold tau used for authorization. */
    float threshold() const { return threshold_; }

    /** @brief Returns the current finite state (IDLE, AUTHORIZED, or ALARM). */
    GuardState state() const { return currentState_; }

    /**
     * @brief Pushes one 20 Hz normalized control sample into the circular window and
     *        triggers neural network classification every `kStrideSize` (10) samples.
     */
    GuardEvaluationResult pushSample(float throttle, float brake, float steering,
                                     float dThrottle, float dSteering) {
        // Reject non-finite telemetry to prevent NaN corruption and std::sort UB
        if (!std::isfinite(throttle) || !std::isfinite(brake) || !std::isfinite(steering) ||
            !std::isfinite(dThrottle) || !std::isfinite(dSteering)) {
            return {false, currentState_, lastRawProb_, lastSmoothProb_, unauthStreak_};
        }

        // Insert newest sample into the 40-slot circular buffer
        ring_[head_][0] = throttle;
        ring_[head_][1] = brake;
        ring_[head_][2] = steering;
        ring_[head_][3] = dThrottle;
        ring_[head_][4] = dSteering;
        head_ = (head_ + 1) % kWindowSize;
        if (count_ < kWindowSize) {
            count_++;
        }

        samplesSinceEval_++;

        // Warm-up phase until the first full 2.0-second window (40 samples) is populated
        if (count_ < kWindowSize) {
            return {false, currentState_, 0.5f, 0.5f, unauthStreak_};
        }

        // Only evaluate every 0.5-second stride (10 samples)
        if (samplesSinceEval_ < kStrideSize) {
            return {false, currentState_, lastRawProb_, lastSmoothProb_, unauthStreak_};
        }
        samplesSinceEval_ = 0;

        // Unroll circular buffer into chronological order [0 .. kWindowSize - 1]
        float th[kWindowSize];
        float br[kWindowSize];
        float st[kWindowSize];
        float dth[kWindowSize];
        float dst[kWindowSize];

        const int oldest = head_; // When full, head_ indexes the oldest sample
        float maxTh = 0.0f, maxBr = 0.0f, maxAbsSt = 0.0f, maxAbsDst = 0.0f;

        for (int i = 0; i < kWindowSize; i++) {
            const int idx = (oldest + i) % kWindowSize;
            th[i]  = ring_[idx][0];
            br[i]  = ring_[idx][1];
            st[i]  = ring_[idx][2];
            dth[i] = ring_[idx][3];
            dst[i] = ring_[idx][4];

            if (th[i] > maxTh) maxTh = th[i];
            if (br[i] > maxBr) maxBr = br[i];
            const float absSt = fabsf(st[i]);
            const float absDst = fabsf(dst[i]);
            if (absSt > maxAbsSt) maxAbsSt = absSt;
            if (absDst > maxAbsDst) maxAbsDst = absDst;
        }

        // 1. Stationary / IDLE check across the 2.0s window (identical to Python pipeline):
        //    clears the 4-window smoother across stops while FREEZING unauthStreak_ and inAlarm_
        //    so brief parked pauses cannot reset an impostor's accumulated anomaly state.
        if (maxTh < 0.02f && maxBr < 0.02f && maxAbsSt < 0.03f && maxAbsDst < 0.05f) {
            probHead_ = 0;
            probCount_ = 0;
            currentState_ = GuardState::IDLE;
            lastRawProb_ = 0.5f;
            lastSmoothProb_ = 0.5f;
            return {true, currentState_, 0.5f, 0.5f, unauthStreak_};
        }

        // 2. Extract the 16 track-invariant behavioral control features
        float feats[DrivePrintWeights::INPUT_DIM];
        extractFeatures16(th, br, st, dth, dst, maxAbsDst, feats);

        // 3. Execute MLP neural network forward pass
        const float rawProb = forwardPassMLP(feats);

        // 4. Smooth posterior probabilities across recent evaluations
        probHist_[probHead_] = rawProb;
        probHead_ = (probHead_ + 1) % kSmoothLen;
        if (probCount_ < kSmoothLen) {
            probCount_++;
        }
        float sumProb = 0.0f;
        for (int i = 0; i < probCount_; i++) {
            sumProb += probHist_[i];
        }
        const float smoothProb = sumProb / static_cast<float>(probCount_);

        // 5. Symmetric decaying anomaly counter [0, K] with clamped unlock hysteresis (+0.10, max 0.95)
        const float activeThreshold = inAlarm_
            ? fmaxf(threshold_, fminf(threshold_ + 0.10f, 0.95f))
            : threshold_;

        if (smoothProb < activeThreshold) {
            if (unauthStreak_ < GUARD_ALARM_CONSECUTIVE_WINDOWS) {
                unauthStreak_++;
            }
            if (unauthStreak_ >= GUARD_ALARM_CONSECUTIVE_WINDOWS) {
                inAlarm_ = true;
            }
        } else {
            if (unauthStreak_ > 0U) {
                unauthStreak_--;
            }
            if (inAlarm_ && unauthStreak_ == 0U) {
                inAlarm_ = false;
            }
        }
        currentState_ = inAlarm_ ? GuardState::ALARM : GuardState::AUTHORIZED;

        lastRawProb_ = rawProb;
        lastSmoothProb_ = smoothProb;
        return {true, currentState_, rawProb, smoothProb, unauthStreak_};
    }

private:
    float ring_[kWindowSize][kChannels] = {};
    int head_ = 0;
    int count_ = 0;
    int samplesSinceEval_ = 0;

    float probHist_[kSmoothLen] = {};
    int probHead_ = 0;
    int probCount_ = 0;

    float threshold_ = DrivePrintWeights::CALIBRATED_THRESHOLD;
    float lastRawProb_ = 0.5f;
    float lastSmoothProb_ = 0.5f;
    uint32_t unauthStreak_ = 0;
    GuardState currentState_ = GuardState::IDLE;
    bool inAlarm_ = false;  // Occupies existing struct tail padding (sizeof remains 856 B)

    /**
     * @brief Computes the arithmetic mean over `n` float32 samples.
     */
    static float computeMean(const float* arr, int n) {
        if (n <= 0) return 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < n; i++) sum += arr[i];
        return sum / static_cast<float>(n);
    }

    /**
     * @brief Computes population standard deviation (ddof=0) matching `numpy.std()`.
     */
    static float computePopStd(const float* arr, int n, float meanVal) {
        if (n <= 0) return 0.0f;
        float sq = 0.0f;
        for (int i = 0; i < n; i++) {
            const float diff = arr[i] - meanVal;
            sq += diff * diff;
        }
        return sqrtf(sq / static_cast<float>(n));
    }

    /**
     * @brief Extracts the exact 16 behavioral control features in the same order
     *        as `extract_window_features()` in `sim/train_model.py` and
     *        `_window_vec_16()` in `firmware/train_esp32_model.py`.
     */
    static void extractFeatures16(const float* th, const float* br, const float* st,
                                  const float* dth, const float* dst, float maxAbsDst,
                                  float* outFeats) {
        float absDst[kWindowSize];
        float absSt[kWindowSize];
        float absDth[kWindowSize];

        int reversals = 0;
        int fullThCount = 0;
        int coastCount = 0;
        int brEngageCount = 0;

        for (int i = 0; i < kWindowSize; i++) {
            absDst[i] = fabsf(dst[i]);
            absSt[i]  = fabsf(st[i]);
            absDth[i] = fabsf(dth[i]);

            if (i < kWindowSize - 1 &&
                ((dst[i] > 0.0f && dst[i + 1] < 0.0f) || (dst[i] < 0.0f && dst[i + 1] > 0.0f))) {
                reversals++;
            }
            if (th[i] > 0.85f) {
                fullThCount++;
            }
            if (th[i] < 0.05f && br[i] < 0.05f) {
                coastCount++;
            }
            if (br[i] > 0.10f) {
                brEngageCount++;
            }
        }

        const float meanDst = computeMean(dst, kWindowSize);
        const float meanSt  = computeMean(st, kWindowSize);
        const float meanTh  = computeMean(th, kWindowSize);
        const float meanDth = computeMean(dth, kWindowSize);
        const float meanBr  = computeMean(br, kWindowSize);

        // Compute exact NumPy linear-interpolated 90th percentile over sorted |d_steering|
        float sortedAbsDst[kWindowSize];
        for (int i = 0; i < kWindowSize; i++) sortedAbsDst[i] = absDst[i];
        std::sort(sortedAbsDst, sortedAbsDst + kWindowSize);
        const float pos = 0.90f * static_cast<float>(kWindowSize - 1); // 35.1 for N = 40
        const int lo = static_cast<int>(pos);
        const int hi = (lo + 1 < kWindowSize) ? (lo + 1) : lo;
        const float frac = pos - static_cast<float>(lo);
        const float p90Dst = sortedAbsDst[lo] + frac * (sortedAbsDst[hi] - sortedAbsDst[lo]);

        constexpr float invN = 1.0f / static_cast<float>(kWindowSize);

        outFeats[0]  = computeMean(absDst, kWindowSize);          // 1. Mean abs steering rate
        outFeats[1]  = computePopStd(dst, kWindowSize, meanDst);  // 2. Steering rate std
        outFeats[2]  = maxAbsDst;                                 // 3. Maximum absolute steering rate
        outFeats[3]  = static_cast<float>(reversals);             // 4. Steering direction reversals
        outFeats[4]  = computeMean(absSt, kWindowSize);           // 5. Mean abs steering angle
        outFeats[5]  = computePopStd(st, kWindowSize, meanSt);    // 6. Steering angle std
        outFeats[6]  = meanTh;                                    // 7. Mean throttle
        outFeats[7]  = computePopStd(th, kWindowSize, meanTh);    // 8. Throttle std
        outFeats[8]  = computeMean(absDth, kWindowSize);          // 9. Mean abs throttle rate
        outFeats[9]  = computePopStd(dth, kWindowSize, meanDth);  // 10. Throttle rate std
        outFeats[10] = meanBr;                                    // 11. Mean brake
        outFeats[11] = computePopStd(br, kWindowSize, meanBr);    // 12. Brake std
        outFeats[12] = static_cast<float>(fullThCount) * invN;    // 13. Full-throttle ratio
        outFeats[13] = static_cast<float>(coastCount) * invN;     // 14. Zero-pedal coasting ratio
        outFeats[14] = static_cast<float>(brEngageCount) * invN;  // 15. Active braking ratio
        outFeats[15] = p90Dst;                                    // 16. 90th-percentile steering rate
    }

    /**
     * @brief Runs StandardScaler normalization followed by the 2-hidden-layer ReLU + Sigmoid MLP.
     */
    static float forwardPassMLP(const float* rawFeats) {
        using namespace DrivePrintWeights;

        // StandardScaler feature normalization with zero-scale and non-finite protection
        float x[INPUT_DIM];
        for (int i = 0; i < INPUT_DIM; i++) {
            if (!std::isfinite(rawFeats[i])) {
                return 0.0f;
            }
            x[i] = (SCALER_SCALE[i] != 0.0f)
                ? ((rawFeats[i] - SCALER_MEAN[i]) / SCALER_SCALE[i])
                : 0.0f;
            if (!std::isfinite(x[i])) {
                return 0.0f;
            }
        }

        // Hidden Layer 1: ReLU(x * WEIGHTS_L1 + BIASES_L1)
        float h1[HIDDEN1_DIM];
        for (int j = 0; j < HIDDEN1_DIM; j++) {
            float acc = BIASES_L1[j];
            for (int i = 0; i < INPUT_DIM; i++) {
                acc += x[i] * WEIGHTS_L1[i * HIDDEN1_DIM + j];
            }
            if (!std::isfinite(acc)) {
                return 0.0f;
            }
            h1[j] = (acc > 0.0f) ? acc : 0.0f;
        }

        // Hidden Layer 2: ReLU(h1 * WEIGHTS_L2 + BIASES_L2)
        float h2[HIDDEN2_DIM];
        for (int j = 0; j < HIDDEN2_DIM; j++) {
            float acc = BIASES_L2[j];
            for (int i = 0; i < HIDDEN1_DIM; i++) {
                acc += h1[i] * WEIGHTS_L2[i * HIDDEN2_DIM + j];
            }
            if (!std::isfinite(acc)) {
                return 0.0f;
            }
            h2[j] = (acc > 0.0f) ? acc : 0.0f;
        }

        // Output Layer: Clamped Sigmoid(h2 * WEIGHTS_OUT + BIASES_OUT)
        float logit = BIASES_OUT[0];
        for (int i = 0; i < HIDDEN2_DIM; i++) {
            logit += h2[i] * WEIGHTS_OUT[i];
        }
        if (!std::isfinite(logit)) {
            return 0.0f;
        }
        const float clampedLogit = fminf(fmaxf(logit, -40.0f), 40.0f);
        return 1.0f / (1.0f + expf(-clampedLogit));
    }
};
