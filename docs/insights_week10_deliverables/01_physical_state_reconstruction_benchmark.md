# INSIGHTS Physical-State Reconstruction Benchmark

**Version:** 0.1 (Week 10 synthesis)  
**Prepared:** 2026-12-08  
**Platform:** Gymnasium Robotics / MuJoCo, `FetchPickAndPlace-v4`  
**Status:** Evidence-backed research benchmark, not a claim of full vision-only robot autonomy

## 1. Research objective and scope

Evaluate how accurately the gripper's physical state can be reconstructed from different combinations of RGB video, recorded control actions, and virtual IMU measurements. Separate **measured estimator performance** from (a) physical quantities not evaluated and (b) fundamental information limitations of a camera.

The primary six-configuration comparison below measures position, linear velocity, and linear acceleration. **Orientation error, object-position error, and reconstructed event-timing error were not reported for these six configurations.** Do not replace them with fabricated values or infer them from the simulator state files.

## 2. Primary benchmark: six information configurations

Source: `results/week8/deliverable/week8_six_configuration_rmse.csv`. All three numeric columns are **RMSE**, and the comparison is within this report only.

| Configuration | Gripper position RMSE (cm) | Gripper velocity RMSE (m/s) | Gripper acceleration RMSE (m/s²) | Orientation error | Event-timing error |
|---|---:|---:|---:|---|---|
| Perfect State | 0.0000 | 0.0000 | 0.0000 | Not measured | Not measured |
| Pristine RGB | 10.8026 | 0.7056 | 21.8445 | Not measured | Not measured |
| INSIGHTS RGB | 11.2416 | 0.7117 | 21.8299 | Not measured | Not measured |
| INSIGHTS RGB + Actions | 11.8423 | 0.3433 | 9.9129 | Not measured | Not measured |
| INSIGHTS RGB + IMU | 11.9700 | 0.4911 | 13.8175 | Not measured | Not measured |
| INSIGHTS RGB + Actions + IMU | 12.1098 | **0.2815** | **8.8492** | Not measured | Not measured |

**Interpretation against INSIGHTS RGB:**

- Adding **actions** reduced velocity RMSE by approximately **51.8%** and acceleration RMSE by **54.6%**; position RMSE became approximately **5.3% worse**.
- Adding **IMU** reduced velocity RMSE by **31.0%** and acceleration RMSE by **36.7%**; position RMSE became approximately **6.5% worse**.
- Adding **actions + IMU** reduced velocity RMSE by **60.5%** and acceleration RMSE by **59.5%**; position RMSE became approximately **7.7% worse**.
- **Perfect State is a privileged zero-error reference**, not a learned reconstruction system.
- A lower error in one quantity does not imply gains for every quantity. Actions and IMU did **not** improve position RMSE in this comparison.

## 3. Supporting sensitivity experiments

These were separate tests with different evaluation setups and often **reported mean errors rather than RMSE**. Their absolute values must **not** be directly combined with the primary six-configuration table.

### 3.1 Frame-rate sensitivity

Source: `results/week8/fps_results.csv`; corresponding build/evaluation scripts were inspected during Week 10. The same 162 evaluation moments were assessed at each tested rate (147 acceleration pairs). The model was trained with 25 Hz timing, so lower rates introduce training-distribution shift.

| RGB sampling rate | Position error (cm) | Velocity error (m/s) | Acceleration error (m/s²) |
|---|---:|---:|---:|
| 5 FPS | 4.4609 | 0.4606 | 2.0454 |
| 10 FPS | 2.8658 | 0.2229 | 1.3954 |
| 15 FPS | 2.4313 | 0.1253 | 0.8841 |
| 20 FPS | 2.3210 | 0.0995 | 0.7248 |
| 25 FPS | **2.2664** | **0.0839** | **0.6232** |

**Supported finding:** 25 FPS performed best within the tested range. Position error improved only about 2.4% from 20 to 25 FPS, while velocity and acceleration improved about 15.7% and 14.0% respectively. **Not supported:** 25 FPS is a universal optimum, or a universal minimum adequate physical capture rate. The four-frame input spans about 120 ms at 25 FPS, but has a different temporal span when evaluated at lower sampling rates.

### 3.2 Camera viewpoint sensitivity

Source: `results/week8/camera_angle/camera_test_results.csv` and `camera_training_results.csv`.

| View | Position error (cm) | Velocity error (m/s) | Acceleration error (m/s²) | X error (cm) | Y error (cm) | Z error (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Original | 2.1650 | 0.0991 | 1.7105 | 1.1349 | 1.3807 | 0.6693 |
| Front | 2.1888 | 0.1036 | 1.8673 | **0.7643** | 1.6397 | 0.8353 |
| 45 degree | **1.8885** | **0.0917** | **1.6518** | 1.0645 | 1.1733 | **0.5790** |
| Side | 1.9558 | 0.0998 | 1.8486 | 1.2068 | **0.8230** | 0.8945 |
| Overhead | 2.6713 | 0.1729 | 2.2011 | 1.2853 | 0.9746 | 1.6766 |

45-degree gave the best overall reported test errors, while different views performed best for different axes. The training results report differing best epochs (26, 37, 34, 44, 21), suggesting separate model training per view; **camera and trained-estimator effects are not fully isolated**. The experiment does not measure two-camera fusion or establish a universal camera optimum.

### 3.3 Occlusion sensitivity

Source: `results/week8/occlusion/occlusion_results.csv`.

| Target/condition | Occlusion setting | Position error (cm) | Position P95 (cm) | Velocity (m/s) | Acceleration (m/s²) | Reported failure rate (%) |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0% | 1.8885 | 3.8262 | 0.0917 | 1.6518 | 1.0449 |
| Gripper | 100% | 3.1947 | 5.5570 | 0.1354 | 2.1373 | 10.3448 |
| Block | 100% | 2.1352 | 4.2394 | 0.1039 | 1.8163 | 2.6123 |

Nominal full gripper occlusion increased position error by **69.2%** relative to clean data. Nominal full block occlusion increased **gripper** position error by **13.1%**. This does **not** measure recovery of the block's own position. The exact interpretation of `failure_rate_pct` and whether all target pixels were truly invisible require verification in the occlusion evaluator; do **not** equate it to robot task-failure probability.

### 3.4 Missing-frame sensitivity

Source: `results/week8/missing_frames/missing_frame_results.csv`.

| Nominal loss | Position error: random (cm) | Position error: bursty (cm) | Velocity: random / bursty (m/s) | Acceleration: random / bursty (m/s²) |
|---|---:|---:|---|---|
| 1% | 2.2683 | 2.2880 | 0.0854 / 0.0857 | 0.6361 / 0.6445 |
| 5% | 2.2856 | 2.3256 | 0.0865 / 0.0899 | 0.6499 / 0.6896 |
| 10% | 2.3206 | 2.4588 | 0.0890 / 0.0972 | 0.6650 / 0.7479 |
| 20% | 2.3446 | 2.6407 | 0.0948 / 0.1162 | 0.7257 / 0.9526 |

Bursty frame loss led to larger errors than random loss at each nominal loss level. The `affected_mean` counts differ across conditions; interpret this as behavior of the tested missing-frame generator, not an exact general law for every loss distribution.

### 3.5 Sensor delivery latency (not clock synchronization)

Source: `results/week8/latency/latency_results.csv`; evaluator script checked during Week 10. Experiment delayed sensor **arrival/availability**, using held-latest arrived measurements, **not** sensor acquisition timestamps or clock-offset injection.

| Arrival delay (ms) | Position error (cm) | Velocity error (m/s) | Acceleration error (m/s²) |
|---|---:|---:|---:|
| 0 | 1.7875 | **0.0534** | **0.8045** |
| 5 | 2.0206 | 0.1493 | 2.5695 |
| 10 | 2.0206 | 0.1493 | 2.5695 |
| 25 | 1.7633 | 0.0764 | 1.9572 |
| 50 | 2.0487 | 0.1452 | 2.4493 |
| 100 | 2.1711 | 0.1691 | 2.6592 |

Non-monotonic behavior reflects sample timing/availability; it does **not** establish that 25 ms delay is better than 5 ms. No strict clock synchronization tolerance (e.g. ±5 ms) has been experimentally established.

## 4. Downstream robot-control evidence — separate experiment

Week 9 closed-loop evaluations (different models and procedures from the Week 8 six-way benchmark):

| Model/run | Success / attempts | Notes |
|---|---:|---|
| V2 RGB estimator, evaluation seeds 2000–2099 | 80 / 100 | Video-only estimator; closed-loop |
| V3 RGB + action-history estimator, same seeds | 95 / 100 | Further training and model changes: cannot assign *all* gain to action information |
| V3, new seeds 2100–2199 | 91 / 100 | Independent seed group |

**Crucial scope limit:** Controller still had privileged object/goal information, and used the true gripper state for the first three steps. Therefore, 95%/91% are **not** fully video-only autonomous task-success claims. No independent IMU-only control gain was evaluated.

## 5. Observable, partially observable, and unmeasured

| Physical quantity | Evidence status | Scientifically appropriate claim |
|---|---|---|
| Gripper 3D position | Measured | Estimable with error in this task; affected by occlusion, viewpoint, and sampling |
| Gripper linear velocity | Measured | Estimable; improves strongly with actions and IMU in the six-way test |
| Gripper linear acceleration | Measured | Estimable but noisier; improves with actions and IMU |
| Gripper orientation | **Not benchmarked** | Cannot assign an accuracy value |
| Object position reconstructed by vision | **Not independently benchmarked** | Ground-truth object position exists in simulator; that is not a recovered RGB estimate |
| Physical contact/force | **Not benchmarked** | Some contacts/forces can be underdetermined from identical images without additional assumptions |
| Event timing reconstructed from RGB | **Not benchmarked** | Oracle phase step markers are not measurement of recovered-event timing error |
| Full robot joint state | **Not benchmarked** | Simulator observation records gripper finger variables, not complete arm joint telemetry |

**Fundamental vs empirical:** Poor model accuracy does not prove unobservability. A quantity is *non-identifiable from the measured signal* only when distinct physical states/trajectories can generate indistinguishable captured observations under the stated assumptions—for example, different between-frame trajectories with the same sampled images, or different hidden joint configurations with the same visible projection.

## 6. Reproducibility checklist and next validation priorities

- Preserve episode IDs, simulator version, control-rate configuration, train/validation/test seed sets, exact camera calibration, checkpoints, random seeds, and evaluation scripts.
- Record metrics with definition and units (`RMSE` vs `mean norm error`, coordinate frame, component vs vector magnitude, aggregation method). Do not compare values across methods without normalization.
- Include separate fields `orientation_error`, `object_position_error`, and `event_time_error` as **null / not_measured**, not zero.
- Validate nominal 100% occlusion against actual visible pixels; inspect definition of occlusion `failure_rate_pct`.
- To establish an alignment tolerance, inject controlled time-offset/drift independently from network/arrival delays.
- Evaluate paired RGB vs RGB+actions with matched model capacity/training to causally isolate the benefit of actions.

## 7. Verdict

**Supported:** RGB reconstructs useful gripper motion in the tested task; actions and virtual IMU provide major velocity/acceleration gains with low telemetry overhead; capture angle, temporal sampling, visibility, and frame continuity all influence performance.  
**Not established:** Complete 6-DoF reconstruction, direct force/contact inference, universal rate/synchronization requirements, or autonomous operation using RGB alone.
