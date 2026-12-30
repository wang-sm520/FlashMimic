#pragma once

// Drop-in unitree_rl_lab FSM state for FlashMimic on Unitree G1 29-DoF.
// Place in: unitree_rl_lab/deploy/robots/g1_29dof/include/State_FlashMimic.h

#include <atomic>
#include <array>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "FSM/State_RLBase.h"
#include "FlashMimicControllerCore.h"
#include "FlashMimicMotionPack.h"
#include "onnxruntime_cxx_api.h"

class State_FlashMimic final : public FSMState
{
public:
    State_FlashMimic(int state_mode, std::string state_string);
    ~State_FlashMimic();

    void enter() override;
    void run() override;
    void exit() override;

private:
    void load_decoder_params_from_yaml(const YAML::Node& deploy_cfg);
    void init_onnx_session(const std::filesystem::path& onnx_path);
    std::array<float, flashmimic::kNumJoints> run_onnx_inference(
        const std::array<float, flashmimic::kActorObsDim>& obs,
        float& out_infer_ms);

    std::string state_name_;
    float step_dt_ = flashmimic::kExpectedControlDtS;
    int64_t step_dt_ns_ = 20000000LL;
    float lead_in_duration_s_ = 0.0f;
    float closed_loop_lead_in_s_ = 0.5f;
    float settle_duration_s_ = 1.5f;

    // Optional segmented tilt allowance for aerial flips (disabled when flip_window_start_ < 0).
    int flip_window_start_ = -1;
    int flip_window_end_ = -1;
    float flip_bad_orientation_limit_rad_ = 100.0f;

    int ort_intra_op_threads_ = 2;
    bool ort_graph_opt_all_ = true;
    std::vector<int> cpu_affinity_cores_{4, 5};
    float kd_scale_parallel_roll_ = 1.0f;
    float kd_scale_parallel_pitch_ = 1.0f;
    float action_ema_alpha_ = 1.0f;
    std::filesystem::path log_output_dir_;

    flashmimic::MotionPack motion_pack_;
    flashmimic::DecoderParams decoder_params_;
    std::array<float, flashmimic::kNumJoints> cmd_kd_sdk_{};
    std::unique_ptr<flashmimic::FlashMimicControllerCore> controller_;
    flashmimic::TelemetryLogger telemetry_;

    // ONNX Runtime (process-wide shared Ort::Env & cached Ort::Session per unique model/options)
    Ort::MemoryInfo ort_mem_info_{Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU)};
    Ort::RunOptions ort_run_opts_{nullptr};
    std::shared_ptr<Ort::Session> ort_session_;
    std::string input_name_ = "obs";
    std::string output_name_ = "actions";

    // Real-time policy loop state
    std::thread policy_thread_;
    std::atomic<bool> policy_thread_running_{false};
    std::atomic<bool> motion_finished_{false};
    std::atomic<bool> fault_triggered_{false};

    std::mutex cmd_mtx_;
    std::array<float, flashmimic::kNumJoints> target_q_sdk_{};

    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
};

REGISTER_FSM(State_FlashMimic)
