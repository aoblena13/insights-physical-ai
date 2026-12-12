# Week 8 Notes — INSIGHTS Physical Observability Benchmark v2

**Goal:** Find out how recording quality and different available inputs affect reconstruction of the robot gripper's position, velocity, and acceleration.

*These Day 1–5 sections group the Week 8 work by topic. They are a project recap, not a verified calendar-day log.*

## Day 1 — Frame rate, resolution, and compression

**What I worked on**
- Tested how reconstruction changes as video FPS decreases, image resolution decreases, and video compression increases.
- Collected position, velocity, and acceleration mean-error results for each condition.

**What I learned**
- At 5 FPS, mean position error was **4.46 cm**, compared with **2.27 cm at 25 FPS**.
- At 80 × 80 resolution, mean position error was **7.45 cm**, compared with **2.27 cm at 480 × 480**.
- Heavy compression (CRF 42) gave about **7.00 cm** position error, compared with **2.48 cm at CRF 18**.

**Problems I ran into**
- Results from these experiments measured **mean Euclidean error**, not RMSE. I kept those metrics correctly labeled.

**Biggest takeaway**
- Video quality affects how well physical motion can be reconstructed; saving bandwidth has an accuracy cost.

## Day 2 — Missing frames, camera angle, and occlusion

**What I worked on**
- Tested randomly missing frames versus bursts of missing frames.
- Compared camera views and investigated the effect of occlusions.

**What I learned**
- For 20% missing frames, burst loss was worse than random loss for mean position error (**2.64 cm vs 2.34 cm**).
- The **45° camera angle** performed best for position in the camera-angle experiment (about **1.89 cm** mean error).
- Camera position and whether key objects remain visible both affect observability.

**Problems I ran into**
- Different experiments had different test conditions, so their raw errors could not all be placed in one head-to-head performance table.

**Biggest takeaway**
- *Where* and *when* a camera observes the scene can matter as much as pixel count.

## Day 3 — Virtual IMU sampling, noise, and latency

**What I worked on**
- Evaluated video-only and video + IMU reconstruction at 1, 5, 10, 25, 50, and 100 Hz.
- Tested how sensor noise and delays affected reconstruction.

**What I learned**
- At 50 Hz, the video + IMU system measured about **0.0534 m/s** mean velocity error and **0.8045 m/s²** mean acceleration error, better than video-only (**0.0808 m/s** and **1.6999 m/s²**).
- Video-only still had the better mean position error in that experiment.
- Even a small timing mismatch can substantially worsen motion estimates: velocity mean error increased from **0.0534 m/s at 0 ms** added latency to **0.1493 m/s at 5 ms**.

**Problems I ran into**
- Synchronization needs to be checked carefully: using a future sensor sample would make the evaluation misleading.

**Biggest takeaway**
- Sensor value is not only about sampling faster; accurate timing and alignment are critical.

## Day 4 — Verify pristine versus INSIGHTS recordings

**What I worked on**
- Matched the INSIGHTS screen-recorded video to the 100-frame pristine simulation.
- Recovered and checked benchmark ground truth using saved actions and seed 42.
- Tested raw INSIGHTS frames separately from overlay-patched and color-adjusted diagnostic versions.

**What I learned**
- All **100 benchmark steps** could be aligned with the screen recording.
- Outside the counter overlay, the two image sources differed by **MAE 6.1673** and **PSNR 28.4504 dB**.
- Patched/color-corrected views are diagnostic tests, not legitimate replacements for unmodified INSIGHTS RGB in the final benchmark.

**Problems I ran into**
- The screen recording had extra frames and a visible overlay, so it required step matching and careful preprocessing.
- An earlier camera-model evaluation could not be fairly compared to the sensor-model family. I later used one shared video-only checkpoint for Pristine RGB and INSIGHTS RGB.

**Biggest takeaway**
- A video comparison is only trustworthy if it represents the same physical events and the same evaluation model.

## Day 5 — Complete the six configurations and final deliverables

**What I worked on**
- Recorded **401 virtual IMU samples at 100 Hz** for the 100-step benchmark and aligned them into **97 windows of shape (13, 7)**.
- Verified that action history matches the correct observation steps.
- Trained two additional models: **RGB + Actions** and **RGB + Actions + IMU**, using the existing Week 8 dataset (4,504 training and 961 validation samples).
- Evaluated Pristine RGB and all four INSIGHTS variants; calculated vector RMSE rather than reusing mean errors.
- Saved the final six-row CSV and generated the five required plots.

**Final six-configuration results**

| Configuration | Position RMSE (cm) | Velocity RMSE (m/s) | Acceleration RMSE (m/s²) |
|:--|--:|--:|--:|
| Perfect State (ideal) | 0.0000 | 0.0000 | 0.0000 |
| Pristine RGB | 10.8026 | 0.7056 | 21.8445 |
| INSIGHTS RGB | **11.2416** | 0.7117 | 21.8299 |
| INSIGHTS RGB + Actions | 11.8423 | 0.3433 | 9.9129 |
| INSIGHTS RGB + IMU | 11.9700 | 0.4911 | 13.8175 |
| INSIGHTS RGB + Actions + IMU | 12.1098 | **0.2815** | **8.8492** |

*Orientation was not measured. Perfect State is an ideal zero-error reference, not a trained model.*

**What I learned**
- The combined actions + IMU model reduced velocity RMSE by **60.4%** and acceleration RMSE by **59.5%** compared with INSIGHTS RGB alone.
- Position RMSE instead increased by **7.7%**, so extra information did not help every state variable.
- Pristine RGB and INSIGHTS RGB must use the **same checkpoint** for a matched-model comparison.

**Problems I ran into — and how I fixed them**
- **IMU replay failed initially:** position differed by roughly 0.69 mm at step 2. Adding the original `env.render()` call after `env.step(action)` made the replay match the verified benchmark exactly.
- **Sensor alignment:** checked 401 timestamps, prevented future samples, and validated all 97 IMU windows.
- **Action off-by-one risk:** checked the training label against `observations[step, :3]` before using the preceding action history.
- **Missing trained configurations:** trained action-aware models using the existing train/validation splits, without retraining on the benchmark.
- **Inconsistent metrics:** separated the six-configuration **RMSE** table from the five plots of **mean error**.

**Biggest takeaway**
- Video alone was best for **position** in the final INSIGHTS test, but combining video, actions, and IMU was best for **velocity and acceleration**. The type of state being reconstructed determines which extra inputs are most useful.

## Week 8 — Final reflection

The main research question is becoming more specific: **more available information does not necessarily improve every physical-state estimate**. Accurate synchronization, verified ground truth, and a consistent evaluation setup are just as important as adding sensors. I also learned how to handle experimental limitations honestly, especially when comparing mean error versus RMSE and when orientation was never predicted.

## Files I created or used

**Deliverables:**
- `results/week8/deliverable/week8_six_configuration_rmse.csv`
- `results/week8/deliverable/01_error_vs_fps.png`
- `results/week8/deliverable/02_error_vs_resolution.png`
- `results/week8/deliverable/03_error_vs_compression.png`
- `results/week8/deliverable/04_error_vs_sensor_rate.png`
- `results/week8/deliverable/05_error_vs_latency.png`

**Benchmark data and scripts:**
- `results/week8/insights_vs_pristine/benchmark_ground_truth.csv`
- `results/week8/insights_vs_pristine/benchmark_imu_100hz.csv`
- `results/week8/insights_vs_pristine/benchmark_imu_windows_100hz.npz`
- `results/week8/insights_vs_pristine/benchmark_four_model_rmse.csv`
- `scripts/capture/record_week8_benchmark_imu.py`
- `scripts/dataset/build_week8_benchmark_sensor_windows.py`
- `scripts/training/train_week8_action_models.py`
- `scripts/evaluation/evaluate_week8_action_models.py`
- `scripts/evaluation/finalize_week8_comparison.py`
- `scripts/visualization/generate_week8_final_plots.py`

## Next steps

- Preserve the final Week 8 benchmark and scripts for reproducibility.
- Move into the Week 9 AI control-loop work; use the Week 8 observability findings to decide which signals to provide to the controller.
- If orientation becomes necessary, add a dedicated orientation estimate and ground-truth orientation metric instead of assigning it zero error.
