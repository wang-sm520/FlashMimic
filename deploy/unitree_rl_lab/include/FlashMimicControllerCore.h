#pragma once

// Zero-dependency C++17 core for FlashMimic on Unitree G1 29-DoF.
// Matches flashmimic / flashmimic_contract.py bit-for-bit:
//   1. Pure-proprioceptive 1749D 8-term observation vector with history_length=10 ring buffer
//      (chronological oldest -> newest, frame-0 backfill on reset).
//   2. Onboard pelvis IMU t=0 yaw alignment (zero mocap; preserves physical gravity roll/pitch).
//   3. Exact reference_residual + soft-knee (g0, g1) + VFF (tau * dq_ref(t+1)) + clip(+-20)
//      action decoding + optional joint-limit & torque-equivalent PD safety guards.
//   4. Pre-allocated 50 Hz real-time telemetry recorder compatible with analyze_real_g1_log.py.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

#include "FlashMimicMotionPack.h"

namespace flashmimic
{

constexpr size_t kActorObsDim = 1749;
constexpr size_t kHistoryLength = 10;
constexpr double kPiDouble = 3.14159265358979323846;
constexpr float kDefaultMaxLeadInVelRadS = 0.8f;
constexpr uint32_t kMinLeadInSteps = 50u;
constexpr float kDefaultJointPosFaultToleranceRad = 0.25f;
constexpr uint32_t kDefaultMaxConsecutiveEmptyIntersectionSteps = 5u;

// Exact policy -> SDK index map (identical to unitree_rl_lab joint_ids_map & SONIC_POLICY_TO_JOINT).
constexpr std::array<int, kNumJoints> kJointIdsMap = {
    0,  6, 12,  1,  7, 13,  2,  8, 14,  3,
    9, 15, 22,  4, 10, 16, 23,  5, 11, 17,
   24, 18, 25, 19, 26, 20, 27, 21, 28
};

// Exact SDK -> policy index map (SONIC_JOINT_TO_POLICY).
constexpr std::array<int, kNumJoints> kJointToPolicy = {
    0,  3,  6,  9, 13, 17,
    1,  4,  7, 10, 14, 18,
    2,  5,  8,
   11, 15, 19, 21, 23, 25, 27,
   12, 16, 20, 22, 24, 26, 28
};

// Default stand joint positions from locomotion_task.xml (SDK order, rad).
constexpr std::array<float, kNumJoints> kDefaultJointPosSdk = {
    -0.312f, 0.0f, 0.0f, 0.669f, -0.363f, 0.0f,
    -0.312f, 0.0f, 0.0f, 0.669f, -0.363f, 0.0f,
     0.0f,   0.0f, 0.0f,
     0.2f,   0.2f, 0.0f, 0.6f,    0.0f,   0.0f, 0.0f,
     0.2f,  -0.2f, 0.0f, 0.6f,    0.0f,   0.0f, 0.0f
};

// Official unitree_rl_lab FixStand upright stance (SDK order, rad), used by closed-loop settle
// to minimize leg-pose discontinuity when handing back to the Velocity policy.
constexpr std::array<float, kNumJoints> kFixStandJointPosSdk = {
    -0.1f, 0.0f, 0.0f, 0.3f, -0.2f, 0.0f,
    -0.1f, 0.0f, 0.0f, 0.3f, -0.2f, 0.0f,
     0.0f, 0.0f, 0.0f,
     0.0f,  0.25f, 0.0f, 0.97f,  0.15f, 0.0f, 0.0f,
     0.0f, -0.25f, 0.0f, 0.97f, -0.15f, 0.0f, 0.0f
};

// Parallel 2-DoF linkage joint indices in SDK order (L/R ankle and waist roll/pitch).
constexpr std::array<size_t, 3> kParallelRollJointsSdk = {5, 11, 13};
constexpr std::array<size_t, 3> kParallelPitchJointsSdk = {4, 10, 14};

// Canonical G1 training PD gains from g1_flashmimic.xml (SDK order).
constexpr std::array<float, kNumJoints> kSonicKpSdk = {
    99.098f, 99.098f, 40.179f, 99.098f, 28.501f, 28.501f,
    99.098f, 99.098f, 40.179f, 99.098f, 28.501f, 28.501f,
    40.179f, 28.501f, 28.501f,
    14.251f, 14.251f, 14.251f, 14.251f, 14.251f, 16.778f, 16.778f,
    14.251f, 14.251f, 14.251f, 14.251f, 14.251f, 16.778f, 16.778f
};

constexpr std::array<float, kNumJoints> kSonicKdSdk = {
    6.309f, 6.309f, 2.558f, 6.309f, 1.814f, 1.814f,
    6.309f, 6.309f, 2.558f, 6.309f, 1.814f, 1.814f,
    2.558f, 1.814f, 1.814f,
    0.907f, 0.907f, 0.907f, 0.907f, 0.907f, 1.068f, 1.068f,
    0.907f, 0.907f, 0.907f, 0.907f, 0.907f, 1.068f, 1.068f
};

// Canonical G1 training action scale (policy order).
constexpr std::array<float, kNumJoints> kSonicActionScalePolicy = {
    0.3506614565849304f, 0.3506614565849304f, 0.5475464463233948f,
    0.3506614565849304f, 0.3506614565849304f, 0.4385773241519928f,
    0.5475464463233948f, 0.5475464463233948f, 0.4385773241519928f,
    0.3506614565849304f, 0.3506614565849304f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.07450087368488312f, 0.07450087368488312f,
    0.07450087368488312f, 0.07450087368488312f
};

constexpr std::array<float, kNumJoints> kJointLimitLowSdk = {
    -2.5307f, -0.5236f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.5307f, -2.9671f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.618f,  -0.52f,   -0.52f,
    -3.0892f, -1.5882f, -2.618f,  -1.0472f,   -1.97222f, -1.61443f, -1.61443f,
    -3.0892f, -2.2515f, -2.618f,  -1.0472f,   -1.97222f, -1.61443f, -1.61443f
};

constexpr std::array<float, kNumJoints> kJointLimitHighSdk = {
    2.8798f, 2.9671f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.8798f, 0.5236f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.618f,  0.52f,   0.52f,
    2.6704f, 2.2515f, 2.618f,  2.0944f, 1.97222f, 1.61443f, 1.61443f,
    2.6704f, 1.5882f, 2.618f,  2.0944f, 1.97222f, 1.61443f, 1.61443f
};

constexpr std::array<float, kNumJoints> kTorqueLimitModel12Sdk = {
    139.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
    139.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f,  50.0f, 50.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f
};

constexpr std::array<float, kNumJoints> kTorqueLimitG1HwSdk = {
     88.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f,  50.0f, 50.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f
};

// ---------------------------------------------------------------------------
// Quaternion helpers (wxyz convention, matching unisim.utils.math)
// ---------------------------------------------------------------------------

inline std::array<float, 4> quat_normalize(const std::array<float, 4>& q)
{
    const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const float inv = (n > 1e-12f) ? (1.0f / n) : 1.0f;
    return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

inline std::array<float, 4> quat_conjugate(const std::array<float, 4>& q)
{
    return {q[0], -q[1], -q[2], -q[3]};
}

inline std::array<float, 4> quat_mul(const std::array<float, 4>& a, const std::array<float, 4>& b)
{
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

inline std::array<float, 3> quat_apply_inverse(const std::array<float, 4>& q, const std::array<float, 3>& v)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float vx = v[0], vy = v[1], vz = v[2];
    const float tx = 2.0f * (y * vz - z * vy);
    const float ty = 2.0f * (z * vx - x * vz);
    const float tz = 2.0f * (x * vy - y * vx);
    return {
        vx - w * tx + y * tz - z * ty,
        vy - w * ty + z * tx - x * tz,
        vz - w * tz + x * ty - y * tx,
    };
}

// First two columns of rotation matrix, row-major: [R00, R01, R10, R11, R20, R21]
inline std::array<float, 6> quat_to_rot6(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    return {
        1.0f - 2.0f * (yy + zz),
        2.0f * (xy - wz),
        2.0f * (xy + wz),
        1.0f - 2.0f * (xx + zz),
        2.0f * (xz - wy),
        2.0f * (yz + wx),
    };
}

inline std::array<float, 4> yaw_only_quat(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float half = 0.5f * std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {std::cos(half), 0.0f, 0.0f, std::sin(half)};
}

inline std::array<float, 4> compute_yaw_alignment_quat(
    const std::array<float, 4>& robot_quat_0_wxyz,
    const std::array<float, 4>& ref_quat_0_wxyz)
{
    const auto q_rob_yaw = yaw_only_quat(quat_normalize(robot_quat_0_wxyz));
    const auto q_ref_yaw = yaw_only_quat(quat_normalize(ref_quat_0_wxyz));
    return quat_normalize(quat_mul(q_rob_yaw, quat_conjugate(q_ref_yaw)));
}

inline std::array<float, 3> quat_to_rpy_xyz(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float roll = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    const float sinp = std::clamp(2.0f * (w * y - z * x), -1.0f, 1.0f);
    const float pitch = std::asin(sinp);
    const float yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {roll, pitch, yaw};
}

inline float tilt_rad_from_quat(const std::array<float, 4>& quat_wxyz)
{
    const auto q = quat_normalize(quat_wxyz);
    const auto g = quat_apply_inverse(q, {0.0f, 0.0f, -1.0f});
    if (!std::isfinite(g[2])) {
        return std::numeric_limits<float>::infinity();
    }
    const float gz = std::clamp(-g[2], -1.0f, 1.0f);
    return std::fabs(std::acos(gz));
}

// ---------------------------------------------------------------------------
// Fixed-capacity chronological ring buffer (oldest -> newest, backfill on reset)
// ---------------------------------------------------------------------------

template <size_t Dim, size_t History = kHistoryLength>
class RingHistoryBuffer
{
public:
    void reset(const float* first_frame)
    {
        for (size_t h = 0; h < History; ++h) {
            std::copy(first_frame, first_frame + Dim, slots_[h].begin());
        }
        head_ = 0;  // oldest slot index
    }

    void push(const float* frame)
    {
        std::copy(frame, frame + Dim, slots_[head_].begin());
        head_ = (head_ + 1) % History;
    }

    // Write chronological oldest -> newest into dst (History * Dim floats).
    void write_chronological(float* dst) const
    {
        for (size_t i = 0; i < History; ++i) {
            const size_t slot = (head_ + i) % History;
            std::copy(slots_[slot].begin(), slots_[slot].end(), dst + i * Dim);
        }
    }

private:
    std::array<std::array<float, Dim>, History> slots_{};
    size_t head_ = 0;
};

// ---------------------------------------------------------------------------
// Lead-In Duration Helper (Exact Cosine Peak Velocity <= 0.8 rad/s)
// ---------------------------------------------------------------------------

// Cosine blend q(u) = q_start + 0.5 * (1 - cos(pi * u)) * (q_target - q_start), u in [0, 1],
// has continuous peak speed pi * |dq| / (2 * T) and discrete peak speed
// |dq| / dt * sin(pi / (2 * N)) <= pi * |dq| / (2 * N * dt).
// Choosing N >= ceil(pi * max_dq / (2 * max_vel_rad_s * step_dt)) guarantees both <= max_vel_rad_s.
// Fails closed (returns 0u) when any pose endpoint or timing/velocity parameter is non-finite or invalid.
constexpr uint32_t kMaxLeadInSteps = 60000u;
constexpr float kExpectedControlDtS = 0.02f;
constexpr float kControlDtToleranceS = 1e-4f;
constexpr int64_t kMaxStepDtNs = 1000000000LL;  // 1.0 s hard upper bound

// Validate the 50 Hz control timestep and convert to a strictly positive integer
// nanosecond count without float-to-int64 overflow UB. Returns 0 on invalid input.
inline int64_t validate_step_dt_ns(float step_dt)
{
    if (!std::isfinite(step_dt) || step_dt <= 0.0f) {
        return 0;
    }
    const double dt_s = static_cast<double>(step_dt);
    if (std::fabs(dt_s - static_cast<double>(kExpectedControlDtS)) >
        static_cast<double>(kControlDtToleranceS)) {
        return 0;
    }
    const double ns_d = std::round(dt_s * 1e9);
    if (!std::isfinite(ns_d) || ns_d < 1.0 || ns_d > static_cast<double>(kMaxStepDtNs)) {
        return 0;
    }
    return static_cast<int64_t>(ns_d);
}

inline uint32_t compute_safe_lead_in_steps(
    const std::array<float, kNumJoints>& q_start_sdk,
    const std::array<float, kNumJoints>& q_target_sdk,
    float step_dt,
    float max_vel_rad_s = kDefaultMaxLeadInVelRadS,
    uint32_t min_steps = kMinLeadInSteps)
{
    if (!std::isfinite(step_dt) || step_dt <= 0.0f ||
        !std::isfinite(max_vel_rad_s) || max_vel_rad_s <= 0.0f ||
        min_steps > kMaxLeadInSteps) {
        return 0u;
    }
    double max_dq = 0.0;
    for (size_t j = 0; j < kNumJoints; ++j) {
        if (!std::isfinite(q_start_sdk[j]) || !std::isfinite(q_target_sdk[j])) {
            return 0u;
        }
        const double dq = std::fabs(
            static_cast<double>(q_target_sdk[j]) - static_cast<double>(q_start_sdk[j]));
        if (dq > max_dq) {
            max_dq = dq;
        }
    }
    const double denom = 2.0 * static_cast<double>(max_vel_rad_s) * static_cast<double>(step_dt);
    if (!std::isfinite(denom) || denom <= 0.0) {
        return 0u;
    }
    const double raw_needed = (kPiDouble * max_dq) / denom;
    if (!std::isfinite(raw_needed) || raw_needed < 0.0 ||
        raw_needed > static_cast<double>(kMaxLeadInSteps)) {
        return 0u;
    }
    const double needed = std::ceil(raw_needed);
    if (!std::isfinite(needed) || needed < 0.0 ||
        needed > static_cast<double>(kMaxLeadInSteps)) {
        return 0u;
    }
    const uint32_t computed = (needed > 0.0) ? static_cast<uint32_t>(needed) : 0u;
    return std::max(min_steps, computed);
}

// ---------------------------------------------------------------------------
// Decoder & Safety Configuration
// ---------------------------------------------------------------------------

struct DecoderParams
{
    bool reference_residual_mode = true;
    float gain_g0 = 2.25f;
    bool has_gain_max = true;
    float gain_max_g1 = 4.5f;
    bool has_atanh_bound = false;
    float atanh_bound = 20.0f;
    bool tracking_error_gate = false;
    float vff_tau = 0.0637f;
    float action_clip_value = 20.0f;

    bool enable_yaw_alignment = true;
    bool enable_joint_limit_clamp = false;
    float joint_limit_margin_rad = 0.02f;
    bool enable_torque_guard = false;
    float torque_guard_ratio = 0.90f;
    bool use_hw_88nm_hip_pitch_limit = true;
    float joint_pos_fault_tolerance_rad = kDefaultJointPosFaultToleranceRad;
    uint32_t max_consecutive_empty_intersection_steps = kDefaultMaxConsecutiveEmptyIntersectionSteps;
    float bad_orientation_limit_rad = 1.0f;

    std::array<float, kNumJoints> default_joint_pos_sdk = kDefaultJointPosSdk;
    std::array<float, kNumJoints> action_scale_policy = kSonicActionScalePolicy;
    std::array<float, kNumJoints> kp_sdk = kSonicKpSdk;
    std::array<float, kNumJoints> kd_sdk = kSonicKdSdk;
    std::array<float, kNumJoints> joint_limit_low_sdk = kJointLimitLowSdk;
    std::array<float, kNumJoints> joint_limit_high_sdk = kJointLimitHighSdk;
    std::array<float, kNumJoints> torque_limit_model12_sdk = kTorqueLimitModel12Sdk;
    std::array<float, kNumJoints> torque_limit_g1_hw_sdk = kTorqueLimitG1HwSdk;
    std::array<int, 10> future_frame_offsets = {1, 2, 3, 5, 8, 12, 18, 26, 37, 50};
};

// ---------------------------------------------------------------------------
// Closed-Loop Pre-Roll & Upright Stand-Up Settle Helpers
// ---------------------------------------------------------------------------

// Build a synthetic closed-loop pre-roll MotionFrameView that feeds ONLY a stationary upright
// zero-velocity root across all 10 future lookahead slots while smoothly cosine-blending joints
// from q_start_pol to motion_pack.frame(0) (never leaking dynamic clip lookahead into pre-roll).
inline MotionFrameView fill_closed_loop_preroll_frame(
    const MotionPack& pack,
    const std::array<int, 10>& future_frame_offsets,
    const std::array<float, kNumJoints>& q_start_pol,
    uint32_t step_idx,
    uint32_t preroll_steps,
    std::array<float, kNumJoints>& out_q_pol,
    const std::array<float, kNumJoints>& zero_dq_pol,
    std::array<float, kGoalDim>& out_goal)
{
    static constexpr std::array<float, 4> kUprightRefQuat = {1.0f, 0.0f, 0.0f, 0.0f};
    const auto frame0 = pack.frame(0);
    const float pi_f = static_cast<float>(kPiDouble);
    const float u = static_cast<float>(step_idx + 1u) / static_cast<float>(preroll_steps);
    const float w = 0.5f * (1.0f - std::cos(pi_f * u));
    for (size_t i = 0; i < kNumJoints; ++i) {
        out_q_pol[i] = (1.0f - w) * q_start_pol[i] + w * frame0.q_ref_policy[i];
    }
    out_goal.fill(0.0f);
    for (size_t fi = 0; fi < 10; ++fi) {
        const size_t base = fi * 73;
        out_goal[base + 3] = 1.0f;  // upright static rot6 R00
        out_goal[base + 6] = 1.0f;  // upright static rot6 R11
        const uint32_t off = static_cast<uint32_t>(future_frame_offsets[fi]);
        float wf = 1.0f;
        if (step_idx + off < preroll_steps) {
            const float uf = static_cast<float>(step_idx + off + 1u) / static_cast<float>(preroll_steps);
            wf = 0.5f * (1.0f - std::cos(pi_f * uf));
        }
        for (size_t i = 0; i < kNumJoints; ++i) {
            out_goal[base + 15 + i] = (1.0f - wf) * q_start_pol[i] + wf * frame0.q_ref_policy[i];
        }
    }
    return MotionFrameView{
        out_q_pol.data(), zero_dq_pol.data(), kUprightRefQuat.data(), out_goal.data()};
}

// Build a stationary upright FixStand goal vector (all 10 lookahead slots upright at target pose)
// and lock the reference quaternion yaw to the robot's current heading under q_align.
inline void fill_fixstand_settle_buffers(
    const std::array<float, 4>& current_quat_wxyz,
    const std::array<float, 4>& q_align,
    bool enable_yaw_alignment,
    std::array<float, kNumJoints>& out_settle_pol,
    std::array<float, kNumJoints>& out_zero_dq,
    std::array<float, 4>& out_ref_q_stand,
    std::array<float, kGoalDim>& out_stand_goal)
{
    for (size_t i = 0; i < kNumJoints; ++i) {
        out_settle_pol[i] = kFixStandJointPosSdk[kJointIdsMap[i]];
        out_zero_dq[i] = 0.0f;
    }
    out_stand_goal.fill(0.0f);
    for (size_t f = 0; f < 10; ++f) {
        const size_t base = f * 73;
        out_stand_goal[base + 3] = 1.0f;  // upright rot6 R00
        out_stand_goal[base + 6] = 1.0f;  // upright rot6 R11
        for (size_t i = 0; i < kNumJoints; ++i) {
            out_stand_goal[base + 15 + i] = out_settle_pol[i];
        }
    }
    const auto q_yaw_cur = yaw_only_quat(quat_normalize(current_quat_wxyz));
    out_ref_q_stand = enable_yaw_alignment
                          ? quat_normalize(quat_mul(quat_conjugate(q_align), q_yaw_cur))
                          : q_yaw_cur;
}

struct SafeTargetResult
{
    std::array<float, kNumJoints> joint_pos_target_sdk{};
    std::array<float, kNumJoints> estimated_torque_sdk{};
    bool safety_clamped = false;
    bool empty_intersection_clamped = false;
    uint32_t empty_intersection_joint_mask = 0u;
    uint32_t consecutive_empty_intersection_steps = 0u;
    bool ok = true;
    bool finite_ok = true;
    int fault_joint = -1;
};

struct DecodedCommand
{
    std::array<float, kNumJoints> physical_action_policy{};
    std::array<float, kNumJoints> clipped_physical_action_policy{};
    std::array<float, kNumJoints> joint_pos_target_policy{};
    std::array<float, kNumJoints> joint_pos_target_sdk{};
    std::array<float, kNumJoints> estimated_torque_sdk{};
    bool safety_clamped = false;
    bool empty_intersection_clamped = false;
    uint32_t empty_intersection_joint_mask = 0u;
    uint32_t consecutive_empty_intersection_steps = 0u;
    bool finite_ok = true;
    bool safety_fault = false;
    int fault_joint = -1;
};

// ---------------------------------------------------------------------------
// Core Controller (Obs Builder + Action Decoder + Watchdog)
// ---------------------------------------------------------------------------

class FlashMimicControllerCore
{
public:
    explicit FlashMimicControllerCore(const DecoderParams& params = DecoderParams{})
        : params_(params)
    {
        for (size_t i = 0; i < kNumJoints; ++i) {
            default_joint_pos_policy_[i] = params_.default_joint_pos_sdk[kJointIdsMap[i]];
        }
        for (size_t j = 0; j < kNumJoints; ++j) {
            action_scale_sdk_[j] = params_.action_scale_policy[kJointToPolicy[j]];
        }
        last_physical_action_policy_.fill(0.0f);
    }

    void reset(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const MotionFrameView& ref_frame,
        std::array<float, kActorObsDim>& out_obs)
    {
        std::array<float, 4> ref_q{
            ref_frame.root_quat_ref_wxyz[0],
            ref_frame.root_quat_ref_wxyz[1],
            ref_frame.root_quat_ref_wxyz[2],
            ref_frame.root_quat_ref_wxyz[3],
        };
        if (params_.enable_yaw_alignment) {
            q_align_ = compute_yaw_alignment_quat(pelvis_quat_wxyz, ref_q);
        } else {
            q_align_ = {1.0f, 0.0f, 0.0f, 0.0f};
        }
        last_physical_action_policy_.fill(0.0f);
        reset_safety_guard_state();

        SingleFrameTerms terms = compute_terms(
            pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_q);
        hist_ang_vel_.reset(terms.ang_vel.data());
        hist_joint_pos_.reset(terms.q_rel_pol.data());
        hist_joint_vel_.reset(terms.dq_rel_pol.data());
        hist_actions_.reset(terms.u_clip.data());
        hist_gravity_.reset(terms.gravity_b.data());
        hist_root_rot_.reset(terms.root_rot6.data());
        last_gravity_b_ = terms.gravity_b;
        initialized_ = true;

        assemble_obs(ref_frame, out_obs);
    }

    // Re-lock yaw alignment at clip frame 0 after closed-loop pre-roll WITHOUT clearing
    // last_physical_action_policy_ or observation histories (avoids a single-step action jump).
    void realign_yaw(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const float* ref_root_quat_wxyz)
    {
        std::array<float, 4> ref_q{
            ref_root_quat_wxyz[0],
            ref_root_quat_wxyz[1],
            ref_root_quat_wxyz[2],
            ref_root_quat_wxyz[3],
        };
        if (params_.enable_yaw_alignment) {
            q_align_ = compute_yaw_alignment_quat(pelvis_quat_wxyz, ref_q);
        } else {
            q_align_ = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    void build_observation(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const MotionFrameView& ref_frame,
        std::array<float, kActorObsDim>& out_obs)
    {
        if (!initialized_) {
            reset(pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_frame, out_obs);
            return;
        }
        std::array<float, 4> ref_q{
            ref_frame.root_quat_ref_wxyz[0],
            ref_frame.root_quat_ref_wxyz[1],
            ref_frame.root_quat_ref_wxyz[2],
            ref_frame.root_quat_ref_wxyz[3],
        };
        SingleFrameTerms terms = compute_terms(
            pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_q);
        hist_ang_vel_.push(terms.ang_vel.data());
        hist_joint_pos_.push(terms.q_rel_pol.data());
        hist_joint_vel_.push(terms.dq_rel_pol.data());
        hist_actions_.push(terms.u_clip.data());
        hist_gravity_.push(terms.gravity_b.data());
        hist_root_rot_.push(terms.root_rot6.data());
        last_gravity_b_ = terms.gravity_b;

        assemble_obs(ref_frame, out_obs);
    }

    void reset_safety_guard_state()
    {
        consecutive_empty_intersection_steps_ = 0u;
        empty_intersection_clamped_steps_ = 0u;
        max_consecutive_empty_intersection_steps_seen_ = 0u;
    }

    // Unified final command safety checker used by BOTH cosine lead-in and closed-loop RL targets.
    // Computes [q_pos_lo, q_pos_hi] ∩ [q_tau_lo, q_tau_hi]. When transient impact velocity
    // (|Kd * dq| > tau_cap) makes the intersection empty while all inputs are finite and measured
    // joint positions remain within hard limit tolerance, prioritizes strict position safety by
    // clamping to the safe position boundary closest to the torque window (letting motor drivers
    // naturally saturate braking torque) and records explicit empty-intersection telemetry.
    // Flags a hard fault (ok=false -> Passive) ONLY on:
    //   1. Non-finite inputs/parameters or invalid guard configuration (including pos_lo > pos_hi);
    //   2. Measured joint position outside [low - joint_pos_fault_tolerance_rad, high + tol];
    //   3. Consecutive empty-intersection steps exceeding max_consecutive_empty_intersection_steps.
    SafeTargetResult clamp_and_verify_target_sdk(
        const std::array<float, kNumJoints>& raw_target_sdk,
        const std::array<float, kNumJoints>& current_joint_pos_sdk,
        const std::array<float, kNumJoints>& current_joint_vel_sdk)
    {
        auto make_fault = [](bool finite_ok, int fault_joint,
                             uint32_t empty_mask = 0u, uint32_t consec = 0u) -> SafeTargetResult {
            SafeTargetResult f{};
            f.ok = false;
            f.finite_ok = finite_ok;
            f.fault_joint = fault_joint;
            f.empty_intersection_joint_mask = empty_mask;
            f.consecutive_empty_intersection_steps = consec;
            return f;
        };

        SafeTargetResult res{};
        const auto& tau_rated =
            params_.use_hw_88nm_hip_pitch_limit
                ? params_.torque_limit_g1_hw_sdk
                : params_.torque_limit_model12_sdk;

        if (params_.enable_joint_limit_clamp) {
            if (!std::isfinite(params_.joint_limit_margin_rad) || params_.joint_limit_margin_rad < 0.0f) {
                return make_fault(false, -1);
            }
            if (!std::isfinite(params_.joint_pos_fault_tolerance_rad) ||
                params_.joint_pos_fault_tolerance_rad < 0.0f) {
                return make_fault(false, -1);
            }
        }
        if (params_.enable_torque_guard &&
            (!std::isfinite(params_.torque_guard_ratio) || params_.torque_guard_ratio <= 0.0f)) {
            return make_fault(false, -1);
        }

        uint32_t step_empty_mask = 0u;
        int first_empty_joint = -1;

        for (size_t j = 0; j < kNumJoints; ++j) {
            const float q_raw = raw_target_sdk[j];
            const float q_cur = current_joint_pos_sdk[j];
            const float dq_cur = current_joint_vel_sdk[j];
            const float kp = params_.kp_sdk[j];
            const float kd = params_.kd_sdk[j];
            const float rated = tau_rated[j];
            if (!std::isfinite(q_raw) || !std::isfinite(q_cur) || !std::isfinite(dq_cur) ||
                !std::isfinite(kp) || !std::isfinite(kd) || !std::isfinite(rated) ||
                kp <= 0.0f || kd < 0.0f || rated <= 0.0f) {
                return make_fault(false, static_cast<int>(j));
            }

            float lo = -std::numeric_limits<float>::infinity();
            float hi = std::numeric_limits<float>::infinity();
            float pos_lo = -std::numeric_limits<float>::infinity();
            float pos_hi = std::numeric_limits<float>::infinity();
            float q_tau_lo = -std::numeric_limits<float>::infinity();

            if (params_.enable_joint_limit_clamp) {
                const float j_low = params_.joint_limit_low_sdk[j];
                const float j_high = params_.joint_limit_high_sdk[j];
                pos_lo = j_low + params_.joint_limit_margin_rad;
                pos_hi = j_high - params_.joint_limit_margin_rad;
                if (!std::isfinite(pos_lo) || !std::isfinite(pos_hi)) {
                    return make_fault(false, static_cast<int>(j));
                }
                if (pos_lo > pos_hi) {
                    return make_fault(true, static_cast<int>(j));
                }
                const float hard_lo = j_low - params_.joint_pos_fault_tolerance_rad;
                const float hard_hi = j_high + params_.joint_pos_fault_tolerance_rad;
                if (q_cur < hard_lo || q_cur > hard_hi) {
                    return make_fault(true, static_cast<int>(j));
                }
                lo = std::max(lo, pos_lo);
                hi = std::min(hi, pos_hi);
            }

            if (params_.enable_torque_guard) {
                const float tau_cap = params_.torque_guard_ratio * rated;
                q_tau_lo = q_cur + (kd * dq_cur - tau_cap) / kp;
                const float q_tau_hi = q_cur + (kd * dq_cur + tau_cap) / kp;
                if (!std::isfinite(q_tau_lo) || !std::isfinite(q_tau_hi) || q_tau_lo > q_tau_hi) {
                    return make_fault(false, static_cast<int>(j));
                }
                lo = std::max(lo, q_tau_lo);
                hi = std::min(hi, q_tau_hi);
            }

            float q_cmd = q_raw;
            if (lo > hi) {
                step_empty_mask |= (1u << j);
                if (first_empty_joint < 0) {
                    first_empty_joint = static_cast<int>(j);
                }
                q_cmd = (q_tau_lo > pos_hi) ? pos_hi : pos_lo;
                res.safety_clamped = true;
            } else {
                if (q_cmd < lo) {
                    q_cmd = lo;
                    res.safety_clamped = true;
                } else if (q_cmd > hi) {
                    q_cmd = hi;
                    res.safety_clamped = true;
                }
            }
            if (!std::isfinite(q_cmd)) {
                return make_fault(false, static_cast<int>(j));
            }
            res.joint_pos_target_sdk[j] = q_cmd;
            const float tau_raw = kp * (q_cmd - q_cur) - kd * dq_cur;
            if (!std::isfinite(tau_raw)) {
                return make_fault(false, static_cast<int>(j));
            }
            res.estimated_torque_sdk[j] = std::clamp(tau_raw, -rated, rated);
        }

        if (step_empty_mask != 0u) {
            const uint32_t next_consec = consecutive_empty_intersection_steps_ + 1u;
            consecutive_empty_intersection_steps_ = next_consec;
            if (next_consec > params_.max_consecutive_empty_intersection_steps) {
                return make_fault(true, first_empty_joint, step_empty_mask, next_consec);
            }
            empty_intersection_clamped_steps_ += 1u;
            if (next_consec > max_consecutive_empty_intersection_steps_seen_) {
                max_consecutive_empty_intersection_steps_seen_ = next_consec;
            }
            res.empty_intersection_clamped = true;
            res.empty_intersection_joint_mask = step_empty_mask;
            res.consecutive_empty_intersection_steps = next_consec;
            res.safety_clamped = true;
            return res;
        }

        consecutive_empty_intersection_steps_ = 0u;
        return res;
    }

    DecodedCommand decode_action(
        const std::array<float, kNumJoints>& normalized_action_policy,
        const std::array<float, kActorObsDim>& obs,
        const std::array<float, kNumJoints>& current_joint_pos_sdk,
        const std::array<float, kNumJoints>& current_joint_vel_sdk)
    {
        DecodedCommand out{};
        for (size_t i = 0; i < kNumJoints; ++i) {
            if (!std::isfinite(normalized_action_policy[i])) {
                out.finite_ok = false;
                out.safety_fault = true;
                out.fault_joint = static_cast<int>(i);
                return out;
            }
        }

        // Slice offsets matching ACTOR_OBS_LAYOUT in flashmimic_contract.py:
        constexpr size_t kOffsetNewestQRel = 320 - 29;
        constexpr size_t kOffsetRefQ = 990;
        constexpr size_t kOffsetVffDqScaled = 1019 + 44;  // 1063

        for (size_t i = 0; i < kNumJoints; ++i) {
            const float a = std::clamp(normalized_action_policy[i], -1.0f, 1.0f);
            float u_phys = 0.0f;
            if (!params_.reference_residual_mode) {
                u_phys = params_.gain_g0 * a;
            } else {
                const float q_ref = obs[kOffsetRefQ + i];
                const float s_pol = params_.action_scale_policy[i];
                const float base = (q_ref - default_joint_pos_policy_[i]) / s_pol;
                float base_with_vff = base;
                if (params_.vff_tau > 0.0f) {
                    const float dq_ref_next = obs[kOffsetVffDqScaled + i] * 10.0f;
                    base_with_vff += params_.vff_tau * dq_ref_next / s_pol;
                }
                if (!params_.has_atanh_bound) {
                    u_phys = base_with_vff + params_.gain_g0 * a;
                } else {
                    const float a_safe = std::clamp(a, -1.0f + 1e-6f, 1.0f - 1e-6f);
                    const float res = std::clamp(
                        params_.gain_g0 * std::atanh(a_safe), -params_.atanh_bound, params_.atanh_bound);
                    u_phys = base_with_vff + res;
                }
                if (params_.has_gain_max) {
                    float outer = (params_.gain_max_g1 - params_.gain_g0) * a * a * a;
                    if (params_.tracking_error_gate) {
                        const float err = std::fabs(obs[kOffsetNewestQRel + i] / s_pol - base);
                        outer *= std::clamp(err / params_.gain_g0, 0.0f, 1.0f);
                    }
                    u_phys += outer;
                }
            }
            if (!std::isfinite(u_phys)) {
                out.finite_ok = false;
                out.safety_fault = true;
                out.fault_joint = static_cast<int>(i);
                return out;
            }
            out.physical_action_policy[i] = u_phys;
            out.clipped_physical_action_policy[i] =
                std::clamp(u_phys, -params_.action_clip_value, params_.action_clip_value);
        }

        std::array<float, kNumJoints> q_raw_sdk{};
        for (size_t j = 0; j < kNumJoints; ++j) {
            const float u_sdk = out.clipped_physical_action_policy[kJointToPolicy[j]];
            q_raw_sdk[j] = params_.default_joint_pos_sdk[j] + action_scale_sdk_[j] * u_sdk;
        }

        const SafeTargetResult safe =
            clamp_and_verify_target_sdk(q_raw_sdk, current_joint_pos_sdk, current_joint_vel_sdk);
        if (!safe.ok) {
            out.finite_ok = safe.finite_ok;
            out.safety_fault = true;
            out.empty_intersection_joint_mask = safe.empty_intersection_joint_mask;
            out.consecutive_empty_intersection_steps = safe.consecutive_empty_intersection_steps;
            out.fault_joint = safe.fault_joint;
            return out;
        }

        out.joint_pos_target_sdk = safe.joint_pos_target_sdk;
        out.estimated_torque_sdk = safe.estimated_torque_sdk;
        out.safety_clamped = safe.safety_clamped;
        out.empty_intersection_clamped = safe.empty_intersection_clamped;
        out.empty_intersection_joint_mask = safe.empty_intersection_joint_mask;
        out.consecutive_empty_intersection_steps = safe.consecutive_empty_intersection_steps;
        for (size_t i = 0; i < kNumJoints; ++i) {
            out.joint_pos_target_policy[i] = out.joint_pos_target_sdk[kJointIdsMap[i]];
        }

        // CRITICAL: sonic_last_action history stores the executed clipped physical action in [-20, 20],
        // NOT raw normalized ONNX output a in [-1, 1]. When safety clamping altered the motor target,
        // project the post-guard target back to physical action coordinates so the policy's history
        // matches what was actually commanded on the actuators (preserving exact u_clip when unclamped).
        if (out.safety_clamped) {
            for (size_t i = 0; i < kNumJoints; ++i) {
                const float s_pol = params_.action_scale_policy[i];
                if (std::isfinite(s_pol) && std::fabs(s_pol) > 1e-12f) {
                    const float u_exec =
                        (out.joint_pos_target_policy[i] - default_joint_pos_policy_[i]) / s_pol;
                    out.clipped_physical_action_policy[i] =
                        std::clamp(u_exec, -params_.action_clip_value, params_.action_clip_value);
                }
            }
        }
        last_physical_action_policy_ = out.clipped_physical_action_policy;
        return out;
    }

    bool bad_orientation() const
    {
        if (!std::isfinite(last_gravity_b_[2])) {
            return true;
        }
        const float gz = std::clamp(-last_gravity_b_[2], -1.0f, 1.0f);
        return std::fabs(std::acos(gz)) > params_.bad_orientation_limit_rad;
    }

    const std::array<float, 4>& q_align() const { return q_align_; }
    const std::array<float, kNumJoints>& last_physical_action_policy() const
    {
        return last_physical_action_policy_;
    }
    const DecoderParams& params() const { return params_; }
    uint32_t consecutive_empty_intersection_steps() const
    {
        return consecutive_empty_intersection_steps_;
    }
    uint32_t empty_intersection_clamped_steps() const
    {
        return empty_intersection_clamped_steps_;
    }
    uint32_t max_consecutive_empty_intersection_steps_seen() const
    {
        return max_consecutive_empty_intersection_steps_seen_;
    }

private:
    struct SingleFrameTerms
    {
        std::array<float, 3> ang_vel{};
        std::array<float, kNumJoints> q_rel_pol{};
        std::array<float, kNumJoints> dq_rel_pol{};
        std::array<float, kNumJoints> u_clip{};
        std::array<float, 3> gravity_b{};
        std::array<float, 6> root_rot6{};
    };

    SingleFrameTerms compute_terms(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const std::array<float, 4>& ref_quat_wxyz) const
    {
        SingleFrameTerms t{};
        t.ang_vel = pelvis_ang_vel_b;
        for (size_t i = 0; i < kNumJoints; ++i) {
            const int sdk_id = kJointIdsMap[i];
            t.q_rel_pol[i] = joint_pos_sdk[sdk_id] - params_.default_joint_pos_sdk[sdk_id];
            t.dq_rel_pol[i] = joint_vel_sdk[sdk_id];
            t.u_clip[i] = std::clamp(
                last_physical_action_policy_[i], -params_.action_clip_value, params_.action_clip_value);
        }
        t.gravity_b = quat_apply_inverse(pelvis_quat_wxyz, {0.0f, 0.0f, -1.0f});
        const auto q_ref_aligned =
            params_.enable_yaw_alignment ? quat_mul(q_align_, ref_quat_wxyz) : ref_quat_wxyz;
        t.root_rot6 = quat_to_rot6(quat_mul(quat_conjugate(pelvis_quat_wxyz), q_ref_aligned));
        return t;
    }

    void assemble_obs(const MotionFrameView& ref_frame, std::array<float, kActorObsDim>& out_obs) const
    {
        float* ptr = out_obs.data();
        hist_ang_vel_.write_chronological(ptr);      ptr += 30;
        hist_joint_pos_.write_chronological(ptr);    ptr += 290;
        hist_joint_vel_.write_chronological(ptr);    ptr += 290;
        hist_actions_.write_chronological(ptr);      ptr += 290;
        hist_gravity_.write_chronological(ptr);      ptr += 30;
        hist_root_rot_.write_chronological(ptr);     ptr += 60;
        std::copy(ref_frame.q_ref_policy, ref_frame.q_ref_policy + kNumJoints, ptr);
        ptr += kNumJoints;
        std::copy(ref_frame.goal_vec, ref_frame.goal_vec + kGoalDim, ptr);
    }

    DecoderParams params_;
    std::array<float, kNumJoints> default_joint_pos_policy_{};
    std::array<float, kNumJoints> action_scale_sdk_{};
    std::array<float, kNumJoints> last_physical_action_policy_{};
    std::array<float, 4> q_align_{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> last_gravity_b_{0.0f, 0.0f, -1.0f};
    bool initialized_ = false;
    uint32_t consecutive_empty_intersection_steps_ = 0u;
    uint32_t empty_intersection_clamped_steps_ = 0u;
    uint32_t max_consecutive_empty_intersection_steps_seen_ = 0u;

    RingHistoryBuffer<3, kHistoryLength> hist_ang_vel_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_joint_pos_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_joint_vel_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_actions_;
    RingHistoryBuffer<3, kHistoryLength> hist_gravity_;
    RingHistoryBuffer<6, kHistoryLength> hist_root_rot_;
};

// ---------------------------------------------------------------------------
// Pre-allocated 50 Hz Onboard Telemetry Logger (zero disk I/O in RT loop)
// ---------------------------------------------------------------------------

struct TelemetryRow
{
    double t = 0.0;
    std::array<float, kNumJoints> q{};
    std::array<float, kNumJoints> dq{};
    std::array<float, kNumJoints> q_ref{};
    std::array<float, kNumJoints> dq_ref{};
    std::array<float, kNumJoints> tau_est{};
    std::array<float, 3> imu_rpy{};
    std::array<float, 3> imu_gyro{};
    std::array<float, kNumJoints> action{};
    float infer_ms = 0.0f;
    uint8_t empty_intersection_clamped = 0u;
};

class TelemetryLogger
{
public:
    void reserve(size_t max_rows)
    {
        rows_.clear();
        rows_.reserve(max_rows);
    }

    void append(const TelemetryRow& row)
    {
        if (rows_.size() < rows_.capacity()) {
            rows_.push_back(row);
        }
    }

    bool flush_csv(const std::string& path) const
    {
        std::ofstream ofs(path);
        if (!ofs.is_open()) return false;
        ofs << "t";
        auto write_hdr = [&](const char* prefix, size_t n) {
            for (size_t i = 0; i < n; ++i) ofs << "," << prefix << "_" << i;
        };
        write_hdr("q", kNumJoints);
        write_hdr("dq", kNumJoints);
        write_hdr("q_ref", kNumJoints);
        write_hdr("dq_ref", kNumJoints);
        write_hdr("tau_est", kNumJoints);
        write_hdr("imu_rpy", 3);
        write_hdr("imu_gyro", 3);
        write_hdr("action", kNumJoints);
        ofs << ",infer_ms,empty_intersection_clamped\n";

        ofs << std::fixed << std::setprecision(6);
        for (const auto& r : rows_) {
            ofs << r.t;
            auto write_arr = [&](const auto& arr) {
                for (float v : arr) ofs << "," << v;
            };
            write_arr(r.q);
            write_arr(r.dq);
            write_arr(r.q_ref);
            write_arr(r.dq_ref);
            write_arr(r.tau_est);
            write_arr(r.imu_rpy);
            write_arr(r.imu_gyro);
            write_arr(r.action);
            ofs << "," << r.infer_ms << "," << static_cast<unsigned>(r.empty_intersection_clamped) << "\n";
        }
        return ofs.good();
    }

    size_t size() const { return rows_.size(); }

private:
    std::vector<TelemetryRow> rows_;
};

}  // namespace flashmimic
