# Unitree `unitree_rl_lab` (G1 29-DoF) Drop-In Integration Guide

This C++17 adapter integrates FlashMimic ONNX policies (`exported/policy.onnx`), deployment parameters (`params/deploy.yaml`), and 50 Hz binary motion packs (`*.bin`) directly into `unitreerobotics/unitree_rl_lab` (`deploy/robots/g1_29dof/`).

## 1. File Mapping (Drop-In)

Assuming `unitreerobotics/unitree_rl_lab` is cloned at `$UNITREE_RL_LAB`:

| FlashMimic File | Target Path in `$UNITREE_RL_LAB` | Purpose |
| --- | --- | --- |
| `include/FlashMimicMotionPack.h` | `deploy/robots/g1_29dof/include/FlashMimicMotionPack.h` | Zero-dependency C++17 reader for 50 Hz binary motion packs (`FMM1` / `FBM1`) |
| `include/FlashMimicControllerCore.h` | `deploy/robots/g1_29dof/include/FlashMimicControllerCore.h` | 1749D observation builder, 10-frame ring buffer, `t=0` IMU yaw alignment & `realign_yaw()`, `reference_residual + soft-knee + VFF` decoder, zero-leakage closed-loop pre-roll & FixStand settle helpers, joint/torque safety guards, 50 Hz telemetry logger |
| `include/State_FlashMimic.h` | `deploy/robots/g1_29dof/include/State_FlashMimic.h` | `REGISTER_FSM(State_FlashMimic)` FSM state header (shared ORT session, interruptible `wake_cv_`, optional `flip_window_*`) |
| `src/State_FlashMimic.cpp` | `deploy/robots/g1_29dof/src/State_FlashMimic.cpp` | 50 Hz real-time ONNXRuntime loop with process-wide shared `Ort::Env`/session cache, zero-leakage closed-loop pre-roll (`t < 0` logged) + Frame-0 `realign_yaw()`, closed-loop FixStand settle, `kd` core sync, interruptible E-stop wake, and atomic `.tmp -> .csv` background flush |
| `src/main_example.cpp` | `deploy/robots/g1_29dof/main.cpp` (reference) | Shows required `#include "State_FlashMimic.h"` linker registration and fail-closed `rt/lowcmd` channel guard |
| `framework_patches/isaaclab/devices/keyboard/keyboard.h` | `deploy/include/isaaclab/devices/keyboard/keyboard.h` | **P0 fix**: skips reader thread when stdin is non-TTY (detached `</dev/null`), eliminating 100% CPU busy-spin on Orin Core 4 + guards `_key` with `std::mutex` |
| `framework_patches/FSM/{BaseState,FSMState,CtrlFSM}.h` | `deploy/include/FSM/` | **P0 fix**: adds `pre_enter()` / `post_enter()` and pairs `lowcmd->lock()` with `unlockAndPublish()`, fixing upstream UB where `post_run()` unlocked an unowned mutex |
| `config/fsm_config_snippet.yaml` | `deploy/robots/g1_29dof/config/config.yaml` (merge) | Conflict-free `Velocity -> FlashMimic -> Velocity` FSM configuration |
| `scripts/run_g1_ctrl.sh` | `deploy/robots/g1_29dof/scripts/run_g1_ctrl.sh` (optional) | Duplicate-process-safe launcher with optional relocatable `libs/` and `/dev/shm` console logging |
| `scripts/ram_telemetry_uploader.py` | `deploy/robots/g1_29dof/scripts/ram_telemetry_uploader.py` (optional) | Zero-disk-IO RAM CSV uploader to a workstation HTTP receiver |
| `exported/policy.onnx` + `params/deploy.yaml` | `deploy/robots/g1_29dof/config/policy/flashmimic/g1_default/` | Exported policy & canonical G1 PD / decoder config |
| `motions/*.bin` | `deploy/robots/g1_29dof/config/policy/flashmimic/motions/` | 50 Hz binary motion packs |

## 2. Critical Interface Contracts & Real-G1 Lessons

1. **Explicit Header Registration in `main.cpp`**: `unitree_rl_lab` compiles `src/*.cpp` into a static library before linking `g1_ctrl`. You **must** add `#include "State_FlashMimic.h"` to `main.cpp` (see `src/main_example.cpp`); otherwise the linker drops `State_FlashMimic.o` and `CtrlFSM` throws `Unknown FSM type FlashMimic`.
2. **Apply the Two P0 `unitree_rl_lab` Framework Patches (`framework_patches/`)**:
   - **`keyboard.h` non-TTY EOF spin**: Upstream `Keyboard` spawns a `select()`/`read()` loop on `stdin` even when launched detached with `</dev/null`, causing an immediate-EOF 100% CPU busy-spin that competes directly with ORT on Jetson Orin Core 4. Applying `framework_patches/isaaclab/devices/keyboard/keyboard.h` drops detached idle CPU from `~170–190%` to `<40%` and lowers ORT inference latency from `~3.8 ms` to `~2.8 ms`.
   - **Paired `lowcmd->lock()` / `unlockAndPublish()`**: Upstream `FSMState::post_run()` calls `lowcmd->unlockAndPublish()` without a matching `lowcmd->lock()` in `pre_run()` (POSIX mutex UB). Applying `framework_patches/FSM/{BaseState,FSMState,CtrlFSM}.h` pairs locks cleanly across both `enter()` and `run()`.
3. **Fail-Closed `rt/lowcmd` Ownership**: On startup, if another publisher (typically the factory motion service) is active on `rt/lowcmd`, call `unitree::robot::go2::shutdown()`, recheck, and **exit immediately** if `rt/lowcmd` is still active so two controllers never fight the actuators.
4. **Closed-Loop Pre-Roll (`realign_yaw`) & FixStand Settle**:
   - On a standing floor, avoid open-loop PD interpolation (`lead_in_duration_s: 0.0`) toward asymmetric mid-stride clip frames, which lacks active balance feedback.
   - Trigger FlashMimic states from active `Velocity` balance with `closed_loop_lead_in_s: 0.5` and `settle_duration_s: 1.5` (`finish_state: Velocity`).
   - During pre-roll, `fill_closed_loop_preroll_frame()` feeds strictly stationary upright zero-velocity root across all 10 lookahead slots while smoothly cosine-blending joints to clip frame 0 (never leaking dynamic clip lookahead into pre-roll). Every pre-roll step is logged with negative monotonic timestamps `t < 0` so clip frame 0 begins at `t = 0.0`. Right at clip frame 0, `controller_->realign_yaw(...)` re-locks `q_align_` without resetting `last_physical_action` or the 10-frame history ring buffers.
   - Phase D (`settle_duration_s`) keeps constant upright `kFixStandJointPosSdk` under active closed-loop balance with locked current yaw before returning to `Velocity`.
5. **Process-Wide Shared ONNXRuntime Session & Portable `RPATH`**:
   - `State_FlashMimic` caches `Ort::Env` and `Ort::Session` process-wide keyed by canonical `policy.onnx` path + thread/optimization/affinity tuple, so 20+ motion FSM states sharing one policy create only **one** ORT worker pool (no core contention on `[4, 5]`).
   - In `CMakeLists.txt`, set `CMAKE_BUILD_WITH_INSTALL_RPATH ON` and `CMAKE_INSTALL_RPATH "$ORIGIN/../libs"` so relocatable deploy bundles resolve bundled `libonnxruntime.so.1` / `libddsc*.so.0` without depending on hardcoded paths or `LD_LIBRARY_PATH`.
6. **Training-Aligned PD Gains & Parallel 2-DoF `kd` Sync**:
   - Default `kd_scale_parallel_roll: 1.0` and `kd_scale_parallel_pitch: 1.0` match training PD gains identically. If overriding parallel 2-DoF ankle/waist damping (`{5, 11, 13}` / `{4, 10, 14}`), `State_FlashMimic` syncs `decoder_params_.kd_sdk = cmd_kd_sdk_` so telemetry `tau_est` and the torque guard always reflect the actual commanded motor damping.
7. **Sub-Millisecond E-Stop Wake & Atomic Zero-Disk-IO Telemetry**:
   - The 50 Hz loop sleeps on an interruptible `std::condition_variable::wait_until` (`wake_cv_`) with a burst catch-up guard, waking immediately on `exit()` / `LT + B` Passive E-stop instead of blocking up to 20 ms.
   - `State_FlashMimic::exit()` moves the pre-allocated RAM telemetry buffer to a detached background writer that flushes to `<file>.csv.tmp` and atomically renames to `<file>.csv`, preventing `CtrlFSM` handover stalls and ensuring `scripts/ram_telemetry_uploader.py` never reads a half-written CSV.
8. **Static ONNX Shape, Physical Action History & Hardware Safety Envelopes**:
   - `flashmimic-export` outputs static `obs: float32[1, 1749] -> actions: float32[1, 29]` with the frozen Welford normalizer fused inside ONNX. Both `flashmimic_*` and legacy `flashbfm_*` YAML keys are accepted (fail-closed if decoder section is missing).
   - The 10-frame action history (`obs[610:900]`) stores the executed clipped physical action `u_clip = clip(u_phys, -20, 20)` in policy order — **not** the raw normalized ONNX output `a in [-1, 1]`.
   - Keep `Passive` (`LT + B`) bound unconditionally from every state. For aerial flip motions, optionally configure `flip_window_start` / `flip_window_end` / `flip_bad_orientation_limit_rad` so full-rotation tilt is permitted strictly inside the flight window while keeping `bad_orientation_limit_rad` active during takeoff, landing, and settle.
   - Set `use_hw_88nm_hip_pitch_limit: true` in `deploy.yaml` for standard 88 Nm G1 hip-pitch hardware. Transient empty `[pos] ∩ [tau]` intersections clamp to the nearest safe position boundary with explicit telemetry; sustained empty intersections beyond `max_consecutive_empty_intersection_steps` (default `5`), joint over-travel, bad orientation, or non-finite values fault immediately to `Passive`.

## 3. Standalone C++17 Verification

Build and run the zero-dependency unit test without needing `unitree_rl_lab` or `onnxruntime`:

```bash
make cpp-test
```
