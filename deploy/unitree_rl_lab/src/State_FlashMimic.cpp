// Drop-in unitree_rl_lab FSM state implementation for FlashMimic on Unitree G1 29-DoF.
// Place in: unitree_rl_lab/deploy/robots/g1_29dof/src/State_FlashMimic.cpp

#include "State_FlashMimic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

namespace
{

template <size_t N>
std::array<float, N> yaml_to_array_strict(
    const YAML::Node& node,
    const std::array<float, N>& fallback,
    const char* field_name)
{
    if (!node || node.IsNull()) {
        return fallback;
    }
    if (!node.IsSequence() || node.size() != N) {
        throw std::runtime_error(
            std::string("State_FlashMimic deploy.yaml field '") + field_name +
            "' must be a sequence of length " + std::to_string(N) +
            " (got size " + std::to_string(node.IsSequence() ? node.size() : 0) + ")");
    }
    std::array<float, N> out{};
    for (size_t i = 0; i < N; ++i) {
        const float val = node[i].as<float>();
        if (!std::isfinite(val)) {
            throw std::runtime_error(
                std::string("State_FlashMimic deploy.yaml field '") + field_name +
                "' has non-finite entry at index " + std::to_string(i));
        }
        out[i] = val;
    }
    return out;
}

float yaml_to_finite_float(const YAML::Node& node, const char* field_name)
{
    const float val = node.as<float>();
    if (!std::isfinite(val)) {
        throw std::runtime_error(
            std::string("State_FlashMimic deploy.yaml field '") + field_name + "' must be finite");
    }
    return val;
}

std::string make_timestamp_slug()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&tt, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

bool set_current_thread_affinity(const std::vector<int>& cores)
{
#ifdef __linux__
    if (cores.empty()) {
        return true;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cores) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &set);
        }
    }
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cores;
    return true;
#endif
}

std::string format_cores(const std::vector<int>& cores)
{
    if (cores.empty()) {
        return "none";
    }
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < cores.size(); ++i) {
        if (i > 0) oss << ",";
        oss << cores[i];
    }
    oss << "]";
    return oss.str();
}

// Process-wide singleton Ort::Env + Ort::Session cache keyed by canonical model path & ORT options.
// Collapses N FSM states sharing the same policy ONNX into 1 Ort::Env and 1 Ort::Session,
// preventing duplicate intra-op worker pools and core contention on Jetson Orin.
Ort::Env& shared_ort_env()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "flashmimic_policy");
    return env;
}

struct SharedOrtSessionEntry
{
    std::shared_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;
};

std::mutex& shared_ort_cache_mutex()
{
    static std::mutex mtx;
    return mtx;
}

std::unordered_map<std::string, SharedOrtSessionEntry>& shared_ort_cache()
{
    static std::unordered_map<std::string, SharedOrtSessionEntry> cache;
    return cache;
}

}  // namespace

State_FlashMimic::State_FlashMimic(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string), state_name_(state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    std::filesystem::path motion_bin = cfg["motion_file"].as<std::string>();
    if (!motion_bin.is_absolute()) {
        motion_bin = param::proj_dir / motion_bin;
    }
    std::string err;
    if (!motion_pack_.load(motion_bin.string(), &err)) {
        throw std::runtime_error("State_FlashMimic failed to load motion pack: " + err);
    }

    const YAML::Node deploy_cfg = YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string());
    load_decoder_params_from_yaml(deploy_cfg);

    const double max_lead_in_s =
        static_cast<double>(flashmimic::kMaxLeadInSteps) * static_cast<double>(step_dt_);
    if (cfg["lead_in_duration_s"]) {
        const float raw_lead_in = yaml_to_finite_float(cfg["lead_in_duration_s"], "lead_in_duration_s");
        if (raw_lead_in < 0.0f || static_cast<double>(raw_lead_in) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'lead_in_duration_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        lead_in_duration_s_ = raw_lead_in;
    } else {
        lead_in_duration_s_ = 0.0f;
    }

    if (cfg["closed_loop_lead_in_s"]) {
        const float raw_cl = yaml_to_finite_float(cfg["closed_loop_lead_in_s"], "closed_loop_lead_in_s");
        if (raw_cl < 0.0f || static_cast<double>(raw_cl) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'closed_loop_lead_in_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        closed_loop_lead_in_s_ = raw_cl;
    } else {
        closed_loop_lead_in_s_ = (lead_in_duration_s_ > 0.0f) ? 0.0f : 0.5f;
    }

    if (cfg["settle_duration_s"]) {
        const float raw_settle = yaml_to_finite_float(cfg["settle_duration_s"], "settle_duration_s");
        if (raw_settle < 0.0f || static_cast<double>(raw_settle) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'settle_duration_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        settle_duration_s_ = raw_settle;
    } else {
        settle_duration_s_ = 1.5f;
    }

    if (cfg["flip_window_start"]) {
        flip_window_start_ = cfg["flip_window_start"].as<int>();
    }
    if (cfg["flip_window_end"]) {
        flip_window_end_ = cfg["flip_window_end"].as<int>();
    }
    if (cfg["flip_bad_orientation_limit_rad"]) {
        flip_bad_orientation_limit_rad_ =
            yaml_to_finite_float(cfg["flip_bad_orientation_limit_rad"], "flip_bad_orientation_limit_rad");
        if (flip_bad_orientation_limit_rad_ <= 0.0f) {
            throw std::runtime_error("State_FlashMimic 'flip_bad_orientation_limit_rad' must be > 0");
        }
    }

    if (cfg["ort_intra_op_threads"]) {
        ort_intra_op_threads_ = std::clamp(cfg["ort_intra_op_threads"].as<int>(), 1, 4);
    }
    if (cfg["ort_graph_opt_all"]) {
        ort_graph_opt_all_ = cfg["ort_graph_opt_all"].as<bool>();
    }
    if (cfg["cpu_affinity_cores"]) {
        cpu_affinity_cores_.clear();
        if (cfg["cpu_affinity_cores"].IsSequence()) {
            for (const auto& c : cfg["cpu_affinity_cores"]) {
                const int core_id = c.as<int>();
                if (core_id >= 0) {
                    cpu_affinity_cores_.push_back(core_id);
                }
            }
        }
    }

    if (cfg["kd_scale_parallel_roll"]) {
        kd_scale_parallel_roll_ = yaml_to_finite_float(cfg["kd_scale_parallel_roll"], "kd_scale_parallel_roll");
        if (kd_scale_parallel_roll_ <= 0.0f || kd_scale_parallel_roll_ > 3.0f) {
            throw std::runtime_error("State_FlashMimic 'kd_scale_parallel_roll' must be in (0, 3.0]");
        }
    }
    if (cfg["kd_scale_parallel_pitch"]) {
        kd_scale_parallel_pitch_ = yaml_to_finite_float(cfg["kd_scale_parallel_pitch"], "kd_scale_parallel_pitch");
        if (kd_scale_parallel_pitch_ <= 0.0f || kd_scale_parallel_pitch_ > 3.0f) {
            throw std::runtime_error("State_FlashMimic 'kd_scale_parallel_pitch' must be in (0, 3.0]");
        }
    }
    if (cfg["action_ema_alpha"]) {
        action_ema_alpha_ = yaml_to_finite_float(cfg["action_ema_alpha"], "action_ema_alpha");
        if (action_ema_alpha_ <= 0.0f || action_ema_alpha_ > 1.0f) {
            throw std::runtime_error("State_FlashMimic 'action_ema_alpha' must be in (0, 1.0]");
        }
    }

    // Build commanded motor kd array: adjust ONLY the 6 parallel 2-DoF joints
    // (L/R ankle pitch/roll and waist pitch/roll); leave hip/knee/arm/wrist untouched.
    cmd_kd_sdk_ = decoder_params_.kd_sdk;
    for (size_t j : flashmimic::kParallelRollJointsSdk) {
        cmd_kd_sdk_[j] = decoder_params_.kd_sdk[j] * kd_scale_parallel_roll_;
    }
    for (size_t j : flashmimic::kParallelPitchJointsSdk) {
        cmd_kd_sdk_[j] = decoder_params_.kd_sdk[j] * kd_scale_parallel_pitch_;
    }
    // Keep controller core kd_sdk strictly aligned with commanded motor kd so
    // telemetry tau_est and torque guard always match actual motor damping.
    decoder_params_.kd_sdk = cmd_kd_sdk_;

    if (cfg["log_output_dir"]) {
        log_output_dir_ = cfg["log_output_dir"].as<std::string>();
        if (!log_output_dir_.is_absolute()) {
            log_output_dir_ = param::proj_dir / log_output_dir_;
        }
    } else {
        log_output_dir_ = param::proj_dir / "logs" / "flashmimic";
    }

    init_onnx_session(policy_dir / "exported" / "policy.onnx");
    controller_ = std::make_unique<flashmimic::FlashMimicControllerCore>(decoder_params_);
    target_q_sdk_ = decoder_params_.default_joint_pos_sdk;

    spdlog::info(
        "[State_FlashMimic:{}] Loaded {} ({} frames @ {:.1f} Hz, {:.2f}s) | "
        "lead_in={:.2f}s, cl_preroll={:.2f}s, settle={:.2f}s | "
        "ort={} t={} cores={} | kd_pr=(r:{:.2f}x[{:.3f}], p:{:.2f}x[{:.3f}]) | ema={:.2f} | flip=[{},{}]",
        state_name_, motion_bin.filename().string(),
        motion_pack_.num_frames(), motion_pack_.fps(), motion_pack_.duration_s(),
        lead_in_duration_s_, closed_loop_lead_in_s_, settle_duration_s_,
        ort_graph_opt_all_ ? "ALL" : "EXT", ort_intra_op_threads_, format_cores(cpu_affinity_cores_),
        kd_scale_parallel_roll_, cmd_kd_sdk_[13],
        kd_scale_parallel_pitch_, cmd_kd_sdk_[14],
        action_ema_alpha_, flip_window_start_, flip_window_end_);

    // Automatic transition back to Velocity / FixStand upon clean clip completion.
    const std::string finish_state =
        cfg["finish_state"] ? cfg["finish_state"].as<std::string>() : std::string("Velocity");
    if (FSMStringMap.right.find(finish_state) != FSMStringMap.right.end()) {
        this->registered_checks.emplace_back(
            [this]() -> bool { return motion_finished_.load(std::memory_order_acquire); },
            FSMStringMap.right.at(finish_state));
    }

    // Immediate Passive damped stop on bad orientation, NaN, or safety fault.
    this->registered_checks.emplace_back(
        [this]() -> bool { return fault_triggered_.load(std::memory_order_acquire); },
        FSMStringMap.right.at("Passive"));
}

void State_FlashMimic::load_decoder_params_from_yaml(const YAML::Node& deploy_cfg)
{
    step_dt_ = deploy_cfg["step_dt"]
                   ? yaml_to_finite_float(deploy_cfg["step_dt"], "step_dt")
                   : flashmimic::kExpectedControlDtS;
    step_dt_ns_ = flashmimic::validate_step_dt_ns(step_dt_);
    if (step_dt_ns_ <= 0) {
        throw std::runtime_error(
            "State_FlashMimic deploy.yaml 'step_dt' must be finite and within the 50 Hz control "
            "contract (0.02 +/- 1e-4 s)");
    }

    decoder_params_.kp_sdk =
        yaml_to_array_strict(deploy_cfg["stiffness"], flashmimic::kSonicKpSdk, "stiffness");
    decoder_params_.kd_sdk =
        yaml_to_array_strict(deploy_cfg["damping"], flashmimic::kSonicKdSdk, "damping");
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        if (decoder_params_.kp_sdk[j] <= 0.0f || decoder_params_.kd_sdk[j] < 0.0f) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml requires kp > 0 and kd >= 0 at joint " + std::to_string(j));
        }
    }

    // default_joint_pos in deploy.yaml is in policy order (matching unitree_rl_lab).
    if (deploy_cfg["default_joint_pos"] && !deploy_cfg["default_joint_pos"].IsNull()) {
        std::array<float, flashmimic::kNumJoints> fallback_pol{};
        for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
            fallback_pol[i] = flashmimic::kDefaultJointPosSdk[flashmimic::kJointIdsMap[i]];
        }
        const auto def_pol = yaml_to_array_strict(
            deploy_cfg["default_joint_pos"], fallback_pol, "default_joint_pos");
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            decoder_params_.default_joint_pos_sdk[j] = def_pol[flashmimic::kJointToPolicy[j]];
        }
    }

    if (deploy_cfg["actions"] && deploy_cfg["actions"]["JointPositionAction"] &&
        deploy_cfg["actions"]["JointPositionAction"]["scale"]) {
        decoder_params_.action_scale_policy = yaml_to_array_strict(
            deploy_cfg["actions"]["JointPositionAction"]["scale"],
            flashmimic::kSonicActionScalePolicy,
            "actions.JointPositionAction.scale");
        for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
            if (decoder_params_.action_scale_policy[i] <= 0.0f) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'actions.JointPositionAction.scale' must be > 0 at index " +
                    std::to_string(i));
            }
        }
    }

    YAML::Node goal_obs_node;
    if (deploy_cfg["observations"]) {
        if (deploy_cfg["observations"]["flashmimic_supermimic_goal"]) {
            goal_obs_node = deploy_cfg["observations"]["flashmimic_supermimic_goal"];
        } else if (deploy_cfg["observations"]["flashbfm_supermimic_goal"]) {
            goal_obs_node = deploy_cfg["observations"]["flashbfm_supermimic_goal"];
        }
    }
    if (goal_obs_node && goal_obs_node["params"] && goal_obs_node["params"]["future_frame_offsets"]) {
        const YAML::Node offsets_node = goal_obs_node["params"]["future_frame_offsets"];
        if (!offsets_node.IsSequence() || offsets_node.size() != decoder_params_.future_frame_offsets.size()) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml 'future_frame_offsets' must be a sequence of 10 integers");
        }
        for (size_t i = 0; i < decoder_params_.future_frame_offsets.size(); ++i) {
            const int v = offsets_node[i].as<int>();
            if (v < 1 || (i > 0 && v <= decoder_params_.future_frame_offsets[i - 1])) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'future_frame_offsets' must be strictly increasing >= 1");
            }
            decoder_params_.future_frame_offsets[i] = v;
        }
    }

    const YAML::Node dec = deploy_cfg["flashmimic_decoder"]
                               ? deploy_cfg["flashmimic_decoder"]
                               : deploy_cfg["flashbfm_decoder"];
    if (!dec) {
        throw std::runtime_error(
            "State_FlashMimic deploy.yaml missing required 'flashmimic_decoder' / 'flashbfm_decoder' section");
    }
    {
        if (dec["normalized_action_mode"]) {
            decoder_params_.reference_residual_mode =
                (dec["normalized_action_mode"].as<std::string>() == "reference_residual");
        }
        if (dec["normalized_action_gain"]) {
            decoder_params_.gain_g0 = yaml_to_finite_float(dec["normalized_action_gain"], "normalized_action_gain");
        }
        if (dec["normalized_action_gain_max"] && !dec["normalized_action_gain_max"].IsNull()) {
            decoder_params_.has_gain_max = true;
            decoder_params_.gain_max_g1 =
                yaml_to_finite_float(dec["normalized_action_gain_max"], "normalized_action_gain_max");
        } else {
            decoder_params_.has_gain_max = false;
        }
        if (dec["normalized_action_atanh_bound"] && !dec["normalized_action_atanh_bound"].IsNull()) {
            decoder_params_.has_atanh_bound = true;
            decoder_params_.atanh_bound =
                yaml_to_finite_float(dec["normalized_action_atanh_bound"], "normalized_action_atanh_bound");
        } else {
            decoder_params_.has_atanh_bound = false;
        }
        if (dec["normalized_action_gain_max_gate"] && !dec["normalized_action_gain_max_gate"].IsNull()) {
            decoder_params_.tracking_error_gate =
                (dec["normalized_action_gain_max_gate"].as<std::string>() == "tracking_error");
        }
        if (dec["reference_velocity_feedforward"]) {
            decoder_params_.vff_tau =
                yaml_to_finite_float(dec["reference_velocity_feedforward"], "reference_velocity_feedforward");
        }
        if (dec["action_clip_value"]) {
            decoder_params_.action_clip_value =
                yaml_to_finite_float(dec["action_clip_value"], "action_clip_value");
        }
        if (const YAML::Node safe = dec["safety"]) {
            if (safe["enable_joint_limit_clamp"]) {
                decoder_params_.enable_joint_limit_clamp = safe["enable_joint_limit_clamp"].as<bool>();
            }
            if (safe["joint_limit_margin_rad"]) {
                decoder_params_.joint_limit_margin_rad =
                    yaml_to_finite_float(safe["joint_limit_margin_rad"], "joint_limit_margin_rad");
            }
            decoder_params_.joint_limit_low_sdk = yaml_to_array_strict(
                safe["joint_limit_low_sdk"],
                flashmimic::kJointLimitLowSdk,
                "flashmimic_decoder.safety.joint_limit_low_sdk");
            decoder_params_.joint_limit_high_sdk = yaml_to_array_strict(
                safe["joint_limit_high_sdk"],
                flashmimic::kJointLimitHighSdk,
                "flashmimic_decoder.safety.joint_limit_high_sdk");
            if (safe["enable_torque_guard"]) {
                decoder_params_.enable_torque_guard = safe["enable_torque_guard"].as<bool>();
            }
            if (safe["torque_guard_ratio"]) {
                decoder_params_.torque_guard_ratio =
                    yaml_to_finite_float(safe["torque_guard_ratio"], "torque_guard_ratio");
            }
            decoder_params_.torque_limit_model12_sdk = yaml_to_array_strict(
                safe["torque_limit_sonic_model12_sdk"],
                flashmimic::kTorqueLimitModel12Sdk,
                "flashmimic_decoder.safety.torque_limit_sonic_model12_sdk");
            decoder_params_.torque_limit_g1_hw_sdk = yaml_to_array_strict(
                safe["torque_limit_g1_hw_88nm_hip_pitch_sdk"],
                flashmimic::kTorqueLimitG1HwSdk,
                "flashmimic_decoder.safety.torque_limit_g1_hw_88nm_hip_pitch_sdk");
            if (safe["use_hw_88nm_hip_pitch_limit"]) {
                decoder_params_.use_hw_88nm_hip_pitch_limit = safe["use_hw_88nm_hip_pitch_limit"].as<bool>();
            }
            if (safe["joint_pos_fault_tolerance_rad"]) {
                decoder_params_.joint_pos_fault_tolerance_rad =
                    yaml_to_finite_float(safe["joint_pos_fault_tolerance_rad"], "joint_pos_fault_tolerance_rad");
            }
            if (safe["max_consecutive_empty_intersection_steps"] &&
                !safe["max_consecutive_empty_intersection_steps"].IsNull()) {
                const int max_consec = safe["max_consecutive_empty_intersection_steps"].as<int>();
                if (max_consec < 0) {
                    throw std::runtime_error(
                        "State_FlashMimic deploy.yaml 'max_consecutive_empty_intersection_steps' must be >= 0");
                }
                decoder_params_.max_consecutive_empty_intersection_steps = static_cast<uint32_t>(max_consec);
            }
            if (safe["bad_orientation_limit_rad"]) {
                decoder_params_.bad_orientation_limit_rad =
                    yaml_to_finite_float(safe["bad_orientation_limit_rad"], "bad_orientation_limit_rad");
            }
        }
    }

    if (!std::isfinite(decoder_params_.joint_limit_margin_rad) || decoder_params_.joint_limit_margin_rad < 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'joint_limit_margin_rad' must be finite and >= 0");
    }
    if (!std::isfinite(decoder_params_.joint_pos_fault_tolerance_rad) ||
        decoder_params_.joint_pos_fault_tolerance_rad < 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'joint_pos_fault_tolerance_rad' must be finite and >= 0");
    }
    if (!std::isfinite(decoder_params_.torque_guard_ratio) || decoder_params_.torque_guard_ratio <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'torque_guard_ratio' must be finite and > 0");
    }
    if (!std::isfinite(decoder_params_.bad_orientation_limit_rad) || decoder_params_.bad_orientation_limit_rad <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'bad_orientation_limit_rad' must be finite and > 0");
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        const float lo = decoder_params_.joint_limit_low_sdk[j] +
                         (decoder_params_.enable_joint_limit_clamp ? decoder_params_.joint_limit_margin_rad : 0.0f);
        const float hi = decoder_params_.joint_limit_high_sdk[j] -
                         (decoder_params_.enable_joint_limit_clamp ? decoder_params_.joint_limit_margin_rad : 0.0f);
        if (lo > hi) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml joint_limit_low_sdk > joint_limit_high_sdk (after margin) at joint " +
                std::to_string(j));
        }
        if (decoder_params_.torque_limit_model12_sdk[j] <= 0.0f ||
            decoder_params_.torque_limit_g1_hw_sdk[j] <= 0.0f) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml torque limits must be strictly positive at joint " +
                std::to_string(j));
        }
    }
}

void State_FlashMimic::init_onnx_session(const std::filesystem::path& onnx_path)
{
    std::error_code ec;
    const auto canon_path = std::filesystem::weakly_canonical(onnx_path, ec);
    const std::string path_key = ec ? onnx_path.string() : canon_path.string();
    const std::string cache_key =
        path_key + "|t=" + std::to_string(ort_intra_op_threads_) +
        "|opt=" + (ort_graph_opt_all_ ? "1" : "0") +
        "|cores=" + format_cores(cpu_affinity_cores_);

    {
        std::lock_guard<std::mutex> lk(shared_ort_cache_mutex());
        auto& cache = shared_ort_cache();
        const auto it = cache.find(cache_key);
        if (it != cache.end()) {
            ort_session_ = it->second.session;
            input_name_ = it->second.input_name;
            output_name_ = it->second.output_name;
            spdlog::info("[State_FlashMimic:{}] Reusing cached ORT session ({})",
                         state_name_, onnx_path.filename().string());
            return;
        }
    }

    Ort::SessionOptions ort_opts;
    ort_opts.SetIntraOpNumThreads(ort_intra_op_threads_);
    ort_opts.SetInterOpNumThreads(1);
    ort_opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    ort_opts.SetGraphOptimizationLevel(
        ort_graph_opt_all_ ? GraphOptimizationLevel::ORT_ENABLE_ALL
                           : GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    ort_opts.AddConfigEntry("session.intra_op.allow_spinning", "1");

    // Temporarily pin the calling thread during Session creation so ORT intra-op workers
    // inherit the requested dedicated CPU cores, then restore the caller's original affinity.
#ifdef __linux__
    cpu_set_t orig_set;
    const bool saved_orig =
        !cpu_affinity_cores_.empty() &&
        (pthread_getaffinity_np(pthread_self(), sizeof(orig_set), &orig_set) == 0);
    if (saved_orig) {
        (void)set_current_thread_affinity(cpu_affinity_cores_);
    }
#endif
    std::shared_ptr<Ort::Session> new_session;
    try {
        new_session = std::make_shared<Ort::Session>(shared_ort_env(), onnx_path.c_str(), ort_opts);
    } catch (...) {
#ifdef __linux__
        if (saved_orig) {
            pthread_setaffinity_np(pthread_self(), sizeof(orig_set), &orig_set);
        }
#endif
        throw;
    }
#ifdef __linux__
    if (saved_orig) {
        pthread_setaffinity_np(pthread_self(), sizeof(orig_set), &orig_set);
    }
#endif

    if (new_session->GetInputCount() != 1 || new_session->GetOutputCount() < 1) {
        throw std::runtime_error("State_FlashMimic policy.onnx must have 1 input and >=1 output");
    }

    Ort::AllocatorWithDefaultOptions alloc;
    const std::string in_name = new_session->GetInputNameAllocated(0, alloc).get();
    const std::string out_name = new_session->GetOutputNameAllocated(0, alloc).get();

    const auto in_shape = new_session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_shape = new_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 2 || in_shape[0] != 1 || in_shape[1] != static_cast<int64_t>(flashmimic::kActorObsDim)) {
        throw std::runtime_error("State_FlashMimic policy.onnx input shape must be static [1, 1749]");
    }
    if (out_shape.size() != 2 || out_shape[0] != 1 || out_shape[1] != static_cast<int64_t>(flashmimic::kNumJoints)) {
        throw std::runtime_error("State_FlashMimic policy.onnx output shape must be static [1, 29]");
    }

    ort_session_ = new_session;
    input_name_ = in_name;
    output_name_ = out_name;

    // Warm up ONNX Runtime once per unique session to eliminate first-step JIT latency spike.
    std::array<float, flashmimic::kActorObsDim> dummy_obs{};
    float warmup_ms = 0.0f;
    for (int w = 0; w < 3; ++w) {
        (void)run_onnx_inference(dummy_obs, warmup_ms);
    }

    size_t unique_sessions = 0;
    {
        std::lock_guard<std::mutex> lk(shared_ort_cache_mutex());
        auto& cache = shared_ort_cache();
        cache[cache_key] = SharedOrtSessionEntry{ort_session_, input_name_, output_name_};
        unique_sessions = cache.size();
    }
    spdlog::info("[State_FlashMimic:{}] Created shared ORT session #{} ({}, warmup={:.2f} ms)",
                 state_name_, unique_sessions, onnx_path.filename().string(), warmup_ms);
}

std::array<float, flashmimic::kNumJoints> State_FlashMimic::run_onnx_inference(
    const std::array<float, flashmimic::kActorObsDim>& obs,
    float& out_infer_ms)
{
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    static const std::array<int64_t, 2> kInShape = {1, static_cast<int64_t>(flashmimic::kActorObsDim)};
    static const std::array<int64_t, 2> kOutShape = {1, static_cast<int64_t>(flashmimic::kNumJoints)};
    std::array<float, flashmimic::kActorObsDim> obs_buf = obs;
    std::array<float, flashmimic::kNumJoints> action{};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        ort_mem_info_, obs_buf.data(), obs_buf.size(), kInShape.data(), kInShape.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        ort_mem_info_, action.data(), action.size(), kOutShape.data(), kOutShape.size());

    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    ort_session_->Run(ort_run_opts_, in_names, &input_tensor, 1, out_names, &output_tensor, 1);

    const auto t1 = clock::now();
    out_infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return action;
}

void State_FlashMimic::enter()
{
    motion_finished_.store(false, std::memory_order_release);
    fault_triggered_.store(false, std::memory_order_release);

    // Seed target_q_sdk_ and lowcmd synchronously from the measured startup posture (guarded)
    // BEFORE spawning policy_thread_ so tick 0 holds the exact standing posture during first inference.
    std::array<float, flashmimic::kNumJoints> q_init{};
    std::array<float, flashmimic::kNumJoints> dq_init{};
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            q_init[j] = lowstate->msg_.motor_state()[j].q();
            dq_init[j] = lowstate->msg_.motor_state()[j].dq();
        }
    }
    const auto init_safe = controller_->clamp_and_verify_target_sdk(q_init, q_init, dq_init);
    if (!init_safe.ok) {
        spdlog::error(
            "[State_FlashMimic:{}] Startup posture failed safety verification on joint {}; entering Passive.",
            state_name_, init_safe.fault_joint);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        target_q_sdk_ = init_safe.joint_pos_target_sdk;
    }

    // Explicitly set parallel-ankle PR mode and motor enable mode along with SDK PD gains.
    lowcmd->msg_.mode_pr() = 0;
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].mode() = 1;
        lowcmd->msg_.motor_cmd()[j].q() = init_safe.joint_pos_target_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kp() = decoder_params_.kp_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kd() = cmd_kd_sdk_[j];
        lowcmd->msg_.motor_cmd()[j].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].tau() = 0.0f;
    }

    const int64_t validated_dt_ns = flashmimic::validate_step_dt_ns(step_dt_);
    if (validated_dt_ns <= 0) {
        spdlog::error(
            "[State_FlashMimic:{}] Invalid step_dt={} violated 50 Hz timing contract; entering Passive.",
            state_name_, step_dt_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }
    const auto steady_dt =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::nanoseconds(validated_dt_ns));
    if (steady_dt <= std::chrono::steady_clock::duration::zero()) {
        spdlog::error(
            "[State_FlashMimic:{}] Resolved non-positive steady_clock tick duration; entering Passive.",
            state_name_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }

    auto duration_to_steps = [&](float dur_s) -> uint32_t {
        if (dur_s <= 0.0f) return 0u;
        const double d = std::ceil(static_cast<double>(dur_s) / static_cast<double>(step_dt_));
        if (!std::isfinite(d) || d < 0.0 || d > static_cast<double>(flashmimic::kMaxLeadInSteps)) {
            return flashmimic::kMaxLeadInSteps + 1u;
        }
        return static_cast<uint32_t>(d);
    };

    const uint32_t configured_lead_in_steps = duration_to_steps(lead_in_duration_s_);
    const uint32_t cl_preroll_steps = duration_to_steps(closed_loop_lead_in_s_);
    const uint32_t settle_steps = duration_to_steps(settle_duration_s_);
    if (configured_lead_in_steps > flashmimic::kMaxLeadInSteps ||
        cl_preroll_steps > flashmimic::kMaxLeadInSteps ||
        settle_steps > flashmimic::kMaxLeadInSteps) {
        spdlog::error(
            "[State_FlashMimic:{}] Configured phase duration exceeds safe step bound; entering Passive.",
            state_name_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }
    telemetry_.reserve(
        static_cast<size_t>(cl_preroll_steps) +
        static_cast<size_t>(motion_pack_.num_frames()) +
        static_cast<size_t>(settle_steps) + 64u);

    policy_thread_running_.store(true, std::memory_order_release);
    policy_thread_ = std::thread(
        [this, configured_lead_in_steps, cl_preroll_steps, settle_steps, steady_dt]() {
            if (!cpu_affinity_cores_.empty()) {
                (void)set_current_thread_affinity(cpu_affinity_cores_);
            }

            using clock = std::chrono::steady_clock;
            const auto dt = steady_dt;
            auto next_tick = clock::now() + dt;

            auto advance_tick = [&]() {
                {
                    std::unique_lock<std::mutex> lk(wake_mtx_);
                    wake_cv_.wait_until(lk, next_tick, [this]() {
                        return !policy_thread_running_.load(std::memory_order_acquire);
                    });
                }
                const auto now_after = clock::now();
                next_tick += dt;
                if (next_tick < now_after) {
                    // Prevent burst catch-up ticks if a step ever overruns an entire 20 ms period.
                    next_tick = now_after + dt;
                }
            };

            auto read_state = [&](std::array<float, 4>& quat_wxyz,
                                  std::array<float, 3>& gyro_b,
                                  std::array<float, flashmimic::kNumJoints>& q_sdk,
                                  std::array<float, flashmimic::kNumJoints>& dq_sdk) {
                std::lock_guard<std::mutex> lock(lowstate->mutex_);
                const auto& imu = lowstate->msg_.imu_state();
                quat_wxyz = {
                    imu.quaternion()[0], imu.quaternion()[1], imu.quaternion()[2], imu.quaternion()[3]};
                gyro_b = {imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]};
                for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                    q_sdk[j] = lowstate->msg_.motor_state()[j].q();
                    dq_sdk[j] = lowstate->msg_.motor_state()[j].dq();
                }
            };

            // Optional pre-decode action EMA (shared across pre-roll -> clip -> settle).
            // Applied BEFORE decode_action() so decoded q_target and last_physical_action stay aligned.
            bool ema_initialized = false;
            std::array<float, flashmimic::kNumJoints> ema_action{};
            auto filter_action = [&](const std::array<float, flashmimic::kNumJoints>& raw_act)
                -> std::array<float, flashmimic::kNumJoints> {
                if (action_ema_alpha_ >= 1.0f) {
                    return raw_act;
                }
                if (!ema_initialized) {
                    ema_action = raw_act;
                    ema_initialized = true;
                } else {
                    const float one_minus_a = 1.0f - action_ema_alpha_;
                    for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                        ema_action[i] = action_ema_alpha_ * raw_act[i] + one_minus_a * ema_action[i];
                    }
                }
                return ema_action;
            };

            std::array<float, 4> quat_wxyz{};
            std::array<float, 3> gyro_b{};
            std::array<float, flashmimic::kNumJoints> q_sdk{};
            std::array<float, flashmimic::kNumJoints> dq_sdk{};
            read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);

            const auto frame0 = motion_pack_.frame(0);
            constexpr float kPi = static_cast<float>(flashmimic::kPiDouble);
            constexpr float kRadToDeg = 180.0f / kPi;

            // Phase A (optional): Open-loop cosine lead-in ONLY when lead_in_duration_s > 0.
            // Prefer closed_loop_lead_in_s (Phase B) on a standing floor to maintain active RL balance.
            if (configured_lead_in_steps > 0u) {
                const std::array<float, flashmimic::kNumJoints> q0_start = q_sdk;
                std::array<float, flashmimic::kNumJoints> q0_ref_sdk{};
                for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                    q0_ref_sdk[j] = frame0.q_ref_policy[flashmimic::kJointToPolicy[j]];
                }
                const uint32_t required_lead_in_steps =
                    flashmimic::compute_safe_lead_in_steps(q0_start, q0_ref_sdk, step_dt_);
                if (required_lead_in_steps == 0u) {
                    spdlog::error(
                        "[State_FlashMimic:{}] Non-finite startup pose prevented safe lead-in computation; entering Passive.",
                        state_name_);
                    fault_triggered_.store(true, std::memory_order_release);
                    return;
                }
                const uint32_t lead_in_steps = std::max(configured_lead_in_steps, required_lead_in_steps);

                controller_->reset_safety_guard_state();
                for (uint32_t s = 0; s < lead_in_steps && policy_thread_running_.load(std::memory_order_acquire); ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    }
                    const float lead_tilt = flashmimic::tilt_rad_from_quat(quat_wxyz);
                    if (!std::isfinite(lead_tilt) || lead_tilt > decoder_params_.bad_orientation_limit_rad) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Bad orientation detected during lead-in step {}; entering Passive.",
                            state_name_, s);
                        fault_triggered_.store(true, std::memory_order_release);
                        return;
                    }
                    const float u = static_cast<float>(s + 1) / static_cast<float>(lead_in_steps);
                    const float alpha = 0.5f * (1.0f - std::cos(kPi * u));
                    std::array<float, flashmimic::kNumJoints> q_blend{};
                    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                        q_blend[j] = (1.0f - alpha) * q0_start[j] + alpha * q0_ref_sdk[j];
                    }
                    const auto safe = controller_->clamp_and_verify_target_sdk(q_blend, q_sdk, dq_sdk);
                    if (!safe.ok) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Lead-in command safety fault on joint {} at step {}/{} (consec_empty={}); entering Passive.",
                            state_name_, safe.fault_joint, s, lead_in_steps, safe.consecutive_empty_intersection_steps);
                        fault_triggered_.store(true, std::memory_order_release);
                        return;
                    }
                    if (safe.empty_intersection_clamped) {
                        spdlog::warn(
                            "[State_FlashMimic:{}] Transient empty-intersection clamped to safe pos boundary during lead-in step {} (joint_mask=0x{:x}, consec={}).",
                            state_name_, s, safe.empty_intersection_joint_mask, safe.consecutive_empty_intersection_steps);
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = safe.joint_pos_target_sdk;
                    }
                    advance_tick();
                }
                if (fault_triggered_.load(std::memory_order_acquire) ||
                    !policy_thread_running_.load(std::memory_order_acquire)) {
                    return;
                }
                read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
            }

            std::array<float, flashmimic::kActorObsDim> obs{};
            bool did_cl_preroll = false;

            // Phase B: Closed-loop pre-roll (recommended on standing floor).
            // Feeds ONLY stationary upright zero-velocity root across all 10 lookahead slots while
            // smoothly cosine-blending joints from measured stance -> frame0, records all pre-roll
            // steps with negative timestamps [-T_pr .. -dt], and re-locks yaw at Clip Frame 0.
            if (cl_preroll_steps > 0u) {
                std::array<float, flashmimic::kNumJoints> q_start_pol{};
                std::array<float, flashmimic::kNumJoints> zero_dq{};
                zero_dq.fill(0.0f);
                for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                    q_start_pol[i] = q_sdk[flashmimic::kJointIdsMap[i]];
                }
                const float yaw_pr_start = flashmimic::quat_to_rpy_xyz(quat_wxyz)[2];
                std::array<float, flashmimic::kNumJoints> pr_q_pol{};
                std::array<float, flashmimic::kGoalDim> pr_goal{};

                const auto pr_frame0 = flashmimic::fill_closed_loop_preroll_frame(
                    motion_pack_, decoder_params_.future_frame_offsets, q_start_pol,
                    0u, cl_preroll_steps, pr_q_pol, zero_dq, pr_goal);
                controller_->reset(quat_wxyz, gyro_b, q_sdk, dq_sdk, pr_frame0, obs);

                float pr_max_tilt_deg = 0.0f;
                float pr_infer_sum_ms = 0.0f;
                uint32_t pr_done = 0u;
                for (uint32_t s = 0u;
                     s < cl_preroll_steps && policy_thread_running_.load(std::memory_order_acquire);
                     ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                        const auto pr_frame_s = flashmimic::fill_closed_loop_preroll_frame(
                            motion_pack_, decoder_params_.future_frame_offsets, q_start_pol,
                            s, cl_preroll_steps, pr_q_pol, zero_dq, pr_goal);
                        controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, pr_frame_s, obs);
                    }
                    const float td = flashmimic::tilt_rad_from_quat(quat_wxyz) * kRadToDeg;
                    if (td > pr_max_tilt_deg) pr_max_tilt_deg = td;

                    if (controller_->bad_orientation()) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Bad orientation detected at closed-loop pre-roll step {}; entering Passive.",
                            state_name_, s);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }

                    float infer_ms = 0.0f;
                    const auto raw_action = run_onnx_inference(obs, infer_ms);
                    const auto norm_action = filter_action(raw_action);
                    const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
                    if (!decoded.finite_ok || decoded.safety_fault) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at closed-loop pre-roll step {} (consec_empty={}); entering Passive.",
                            state_name_, decoded.fault_joint, s, decoded.consecutive_empty_intersection_steps);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = decoded.joint_pos_target_sdk;
                    }

                    // Record pre-roll telemetry with negative monotonic timestamps [-T_pr .. -dt].
                    flashmimic::TelemetryRow pr_row{};
                    pr_row.t = -static_cast<double>(cl_preroll_steps - s) * static_cast<double>(step_dt_);
                    pr_row.q = q_sdk;
                    pr_row.dq = dq_sdk;
                    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                        pr_row.q_ref[j] = pr_q_pol[flashmimic::kJointToPolicy[j]];
                        pr_row.dq_ref[j] = 0.0f;
                    }
                    pr_row.tau_est = decoded.estimated_torque_sdk;
                    pr_row.imu_rpy = flashmimic::quat_to_rpy_xyz(quat_wxyz);
                    pr_row.imu_gyro = gyro_b;
                    pr_row.action = norm_action;
                    pr_row.infer_ms = infer_ms;
                    pr_row.empty_intersection_clamped = decoded.empty_intersection_clamped ? 1u : 0u;
                    telemetry_.append(pr_row);

                    pr_infer_sum_ms += infer_ms;
                    ++pr_done;

                    advance_tick();
                }
                if (fault_triggered_.load(std::memory_order_acquire) ||
                    !policy_thread_running_.load(std::memory_order_acquire)) {
                    return;
                }
                did_cl_preroll = true;
                float yaw_diff = flashmimic::quat_to_rpy_xyz(quat_wxyz)[2] - yaw_pr_start;
                while (yaw_diff > kPi) yaw_diff -= 2.0f * kPi;
                while (yaw_diff < -kPi) yaw_diff += 2.0f * kPi;
                spdlog::info(
                    "[State_FlashMimic:{}] Closed-loop pre-roll done ({} steps, max_tilt={:.1f} deg, "
                    "yaw_drift={:.2f} deg, mean_infer={:.2f} ms)",
                    state_name_, pr_done, pr_max_tilt_deg, yaw_diff * kRadToDeg,
                    pr_done > 0u ? (pr_infer_sum_ms / static_cast<float>(pr_done)) : 0.0f);
            } else {
                controller_->reset(quat_wxyz, gyro_b, q_sdk, dq_sdk, frame0, obs);
            }

            // Phase C: 50 Hz closed-loop RL clip execution.
            uint32_t total_logged_steps = 0u;
            for (uint32_t step_idx = 0;
                 step_idx < motion_pack_.num_frames() && policy_thread_running_.load(std::memory_order_acquire);
                 ++step_idx) {
                const auto ref_frame = motion_pack_.frame(step_idx);
                if (step_idx == 0u && did_cl_preroll) {
                    read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    // Re-lock q_align_ at Clip Frame 0 while preserving last_action & history continuity.
                    controller_->realign_yaw(quat_wxyz, ref_frame.root_quat_ref_wxyz);
                    controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, ref_frame, obs);
                } else if (step_idx > 0u) {
                    read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, ref_frame, obs);
                }

                const bool in_flip_window =
                    (flip_window_start_ >= 0 && flip_window_end_ >= flip_window_start_ &&
                     static_cast<int>(step_idx) >= flip_window_start_ &&
                     static_cast<int>(step_idx) <= flip_window_end_);
                const float cur_tilt_rad = flashmimic::tilt_rad_from_quat(quat_wxyz);
                const bool bad_ori =
                    in_flip_window
                        ? (!std::isfinite(cur_tilt_rad) || cur_tilt_rad > flip_bad_orientation_limit_rad_)
                        : controller_->bad_orientation();
                if (bad_ori) {
                    spdlog::error(
                        "[State_FlashMimic:{}] Bad orientation detected at step {} (tilt={:.1f} deg, in_flip_win={}); entering Passive.",
                        state_name_, step_idx, cur_tilt_rad * kRadToDeg, in_flip_window ? 1 : 0);
                    fault_triggered_.store(true, std::memory_order_release);
                    break;
                }

                float infer_ms = 0.0f;
                const auto raw_action = run_onnx_inference(obs, infer_ms);
                const auto norm_action = filter_action(raw_action);
                const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
                if (!decoded.finite_ok || decoded.safety_fault) {
                    spdlog::error(
                        "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at step {} (consec_empty={}); entering Passive.",
                        state_name_, decoded.fault_joint, step_idx, decoded.consecutive_empty_intersection_steps);
                    fault_triggered_.store(true, std::memory_order_release);
                    break;
                }
                if (decoded.empty_intersection_clamped) {
                    spdlog::warn(
                        "[State_FlashMimic:{}] Transient empty-intersection clamped to safe pos boundary at step {} (joint_mask=0x{:x}, consec={}, total={}).",
                        state_name_, step_idx, decoded.empty_intersection_joint_mask,
                        decoded.consecutive_empty_intersection_steps,
                        controller_->empty_intersection_clamped_steps());
                }

                {
                    std::lock_guard<std::mutex> lock(cmd_mtx_);
                    target_q_sdk_ = decoded.joint_pos_target_sdk;
                }

                // Record 50 Hz telemetry in pre-allocated RAM buffer (Clip Frame 0 starts at t = 0.0).
                flashmimic::TelemetryRow row{};
                row.t = static_cast<double>(total_logged_steps) * static_cast<double>(step_dt_);
                row.q = q_sdk;
                row.dq = dq_sdk;
                for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                    const int pol_id = flashmimic::kJointToPolicy[j];
                    row.q_ref[j] = ref_frame.q_ref_policy[pol_id];
                    row.dq_ref[j] = ref_frame.dq_ref_policy[pol_id];
                }
                row.tau_est = decoded.estimated_torque_sdk;
                row.imu_rpy = flashmimic::quat_to_rpy_xyz(quat_wxyz);
                row.imu_gyro = gyro_b;
                row.action = norm_action;
                row.infer_ms = infer_ms;
                row.empty_intersection_clamped = decoded.empty_intersection_clamped ? 1u : 0u;
                telemetry_.append(row);
                ++total_logged_steps;

                advance_tick();
            }

            // Phase D: Closed-loop upright stand-up settle to FixStand posture for smooth
            // handover back to the Velocity policy without leg-pose snap or stumble.
            if (settle_steps > 0u &&
                !fault_triggered_.load(std::memory_order_acquire) &&
                policy_thread_running_.load(std::memory_order_acquire)) {
                read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                std::array<float, flashmimic::kNumJoints> settle_pol{};
                std::array<float, flashmimic::kNumJoints> zero_dq{};
                std::array<float, 4> ref_q_stand{};
                std::array<float, flashmimic::kGoalDim> stand_goal{};
                flashmimic::fill_fixstand_settle_buffers(
                    quat_wxyz,
                    controller_->q_align(),
                    decoder_params_.enable_yaw_alignment,
                    settle_pol,
                    zero_dq,
                    ref_q_stand,
                    stand_goal);
                const flashmimic::MotionFrameView stand_frame{
                    settle_pol.data(), zero_dq.data(), ref_q_stand.data(), stand_goal.data()};

                for (uint32_t s = 0u;
                     s < settle_steps && policy_thread_running_.load(std::memory_order_acquire);
                     ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    }
                    controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, stand_frame, obs);
                    if (controller_->bad_orientation()) {
                        spdlog::error("[State_FlashMimic:{}] Bad orientation detected at settle step {}; entering Passive.",
                                      state_name_, s);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }
                    float infer_ms = 0.0f;
                    const auto raw_action = run_onnx_inference(obs, infer_ms);
                    const auto norm_action = filter_action(raw_action);
                    const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
                    if (!decoded.finite_ok || decoded.safety_fault) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at settle step {} (consec_empty={}); entering Passive.",
                            state_name_, decoded.fault_joint, s, decoded.consecutive_empty_intersection_steps);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = decoded.joint_pos_target_sdk;
                    }
                    flashmimic::TelemetryRow row{};
                    row.t = static_cast<double>(total_logged_steps) * static_cast<double>(step_dt_);
                    row.q = q_sdk;
                    row.dq = dq_sdk;
                    row.q_ref = flashmimic::kFixStandJointPosSdk;
                    row.dq_ref.fill(0.0f);
                    row.tau_est = decoded.estimated_torque_sdk;
                    row.imu_rpy = flashmimic::quat_to_rpy_xyz(quat_wxyz);
                    row.imu_gyro = gyro_b;
                    row.action = norm_action;
                    row.infer_ms = infer_ms;
                    row.empty_intersection_clamped = decoded.empty_intersection_clamped ? 1u : 0u;
                    telemetry_.append(row);
                    ++total_logged_steps;

                    advance_tick();
                }
            }

            if (!fault_triggered_.load(std::memory_order_acquire) &&
                policy_thread_running_.load(std::memory_order_acquire)) {
                motion_finished_.store(true, std::memory_order_release);
            }
        });
}

void State_FlashMimic::run()
{
    std::array<float, flashmimic::kNumJoints> q_cmd{};
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        q_cmd = target_q_sdk_;
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].q() = q_cmd[j];
    }
}

State_FlashMimic::~State_FlashMimic()
{
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        policy_thread_running_.store(false, std::memory_order_release);
    }
    wake_cv_.notify_all();
    if (policy_thread_.joinable()) {
        policy_thread_.join();
    }
}

void State_FlashMimic::exit()
{
    {
        std::lock_guard<std::mutex> lk(wake_mtx_);
        policy_thread_running_.store(false, std::memory_order_release);
    }
    wake_cv_.notify_all();
    if (policy_thread_.joinable()) {
        policy_thread_.join();
    }

    if (telemetry_.size() > 0) {
        // Move telemetry into a detached background writer and atomically rename (.tmp -> .csv)
        // so CtrlFSM never stalls AND ram_telemetry_uploader.py never reads a half-written CSV.
        auto dump = std::make_shared<flashmimic::TelemetryLogger>(std::move(telemetry_));
        const auto out_dir = log_output_dir_;
        const auto st_name = state_name_;
        const auto empty_steps = controller_ ? controller_->empty_intersection_clamped_steps() : 0u;
        const auto max_consec = controller_ ? controller_->max_consecutive_empty_intersection_steps_seen() : 0u;
        std::thread([dump, out_dir, st_name, empty_steps, max_consec]() {
            std::error_code ec;
            std::filesystem::create_directories(out_dir, ec);
            const auto log_path = out_dir / (st_name + "_" + make_timestamp_slug() + ".csv");
            const auto tmp_path = std::filesystem::path(log_path.string() + ".tmp");
            if (dump->flush_csv(tmp_path.string())) {
                std::filesystem::rename(tmp_path, log_path, ec);
                if (!ec) {
                    spdlog::info(
                        "[State_FlashMimic:{}] Saved {} telemetry frames to {} "
                        "(empty_intersection_clamped_steps={}, max_consec_empty={})",
                        st_name, dump->size(), log_path.string(), empty_steps, max_consec);
                } else {
                    spdlog::warn("[State_FlashMimic:{}] Rename {} -> {} failed: {}",
                                 st_name, tmp_path.string(), log_path.string(), ec.message());
                }
            } else {
                spdlog::warn("[State_FlashMimic:{}] Failed to write telemetry CSV to {}",
                             st_name, tmp_path.string());
            }
        }).detach();
    }
}
