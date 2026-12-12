# INSIGHTS Physical Observability Benchmark v2
## Week 8 — Final Experiment Report

**Project:** INSIGHTS Physical AI Capture Benchmark  
**Report date:** December 1, 2026  
**Experiment scope:** Reconstruction of a simulated robot gripper's physical state from RGB video, recorded actions, and a virtual IMU.

## 1. Research question and objective

**Research question:** How much of the true physical state can be reconstructed from different levels of available information?

Week 8 evaluates the impact of recording quality, camera placement, and sensor characteristics on physical-state reconstruction. The final benchmark compares six information configurations on the same 100-step FetchPickAndPlace simulation, with 97 temporally valid four-frame prediction sequences.

## 2. Experimental setup

- **Simulation:** Gymnasium Robotics / MuJoCo `FetchPickAndPlace-v4`.
- **Benchmark:** 100 saved actions, replay seed 42, nominal control rate 25 Hz (0.04 s per action), approximately 4.00 s.
- **Pristine reference:** 100 matched 480 × 480 RGB frames.
- **INSIGHTS recording:** `results/insights_benchmark_v2.mp4`; manually checked and automatically aligned to the 100 simulation steps, cropped/resized to match the pristine view.
- **IMU:** virtual accelerometer/gyroscope, measured at 100 Hz; 401 readings including time zero. Each four-frame prediction uses 13 synchronized measurements.
- **Model inputs:** 2,048-dimensional ResNet18 features from four successive video frames; action-based models add three four-dimensional action commands (12 values); IMU models add a normalized 13 × 7 sensor history (91 values).
- **Evaluation:** 97 position/velocity predictions, 96 adjacent acceleration estimates, against the same benchmark trajectory. Trained model checkpoints were selected using validation data, not this benchmark.

**Verification:** Image-step alignment, benchmark replay trajectory, action-step alignment, sensor timestamps, and no-future-sensor checks all passed. The recorded benchmark IMU trajectory matched the verified ground truth after matching the original render sequence.

## 3. Six-configuration reconstruction comparison

**Metric:** Three-dimensional vector RMSE, calculated as the square root of the mean squared Euclidean error. Lower is better. Acceleration is obtained by differencing successive predicted velocities, not from a separate acceleration head.

| Information configuration | Position RMSE (cm) | Velocity RMSE (m/s) | Acceleration RMSE (m/s²) | Orientation error |
|:--|--:|--:|--:|:--|
| Perfect State (ideal reference) | 0.0000 | 0.0000 | 0.0000 | Not measured |
| Pristine RGB | 10.8026 | 0.7056 | 21.8445 | Not measured |
| INSIGHTS RGB | **11.2416** | 0.7117 | 21.8299 | Not measured |
| INSIGHTS RGB + Actions | 11.8423 | 0.3433 | 9.9129 | Not measured |
| INSIGHTS RGB + IMU | 11.9700 | 0.4911 | 13.8175 | Not measured |
| INSIGHTS RGB + Actions + IMU | 12.1098 | **0.2815** | **8.8492** | Not measured |

**Interpretation:** The combined RGB + Actions + IMU model reduced velocity RMSE by **60.4%** and acceleration RMSE by **59.5%** relative to the INSIGHTS RGB-only model. Its position RMSE increased by **7.7%**. Thus, additional sensor and command information improved motion estimates on this benchmark but did not improve absolute position estimates.

The INSIGHTS RGB-only position RMSE was **4.1%** higher than Pristine RGB (11.2416 cm versus 10.8026 cm) when the **same video-only model** was used. This is the appropriate matched-model comparison; a separate camera-angle checkpoint produced different absolute errors and should not be merged into this final table.

**Comparison caveat:** All measured rows use the same benchmark and feature-extraction approach, but distinct model configurations have separately trained weights. Improvements reflect end-to-end configuration performance, not a perfect isolation of sensor information from training variance. *Perfect State* is a defined ideal reference, not a trained or measured reconstruction. Gripper orientation was not estimated, so orientation error is unavailable rather than zero.

## 4. Recording-quality and sensor-sensitivity plots

**Important:** The following five sensitivity plots report **mean 3D Euclidean error**, not RMSE. They come from their own controlled test datasets and should **not** be numerically compared against the six-configuration benchmark RMSE above. Each plot contains separate position, velocity, and acceleration error panels.

### Figure 1 — Error versus frame rate

![Error versus FPS](../results/week8/deliverable/01_error_vs_fps.png)

Reducing temporal sampling increased reconstruction error. Position mean error was about **4.46 cm at 5 FPS**, versus **2.27 cm at 25 FPS**. Lower FPS also made velocity and acceleration estimation harder because fewer temporal observations were available.

### Figure 2 — Error versus image resolution

![Error versus resolution](../results/week8/deliverable/02_error_vs_resolution.png)

Lower resolution lost useful visual detail: the mean position error was about **7.45 cm at 80 × 80 pixels** compared with **2.27 cm at 480 × 480 pixels** in the resolution test. Higher resolution helped, with smaller gains toward the high-resolution end.

### Figure 3 — Error versus compression

![Error versus compression](../results/week8/deliverable/03_error_vs_compression.png)

Increasing lossy compression increased position error. The CRF 18 condition measured approximately **2.48 cm** mean position error, while CRF 42 measured approximately **7.00 cm**. The lossless PNG reference is displayed as a separate horizontal baseline, **not** as CRF 0.

### Figure 4 — Error versus sensor sampling rate

![Error versus sensor rate](../results/week8/deliverable/04_error_vs_sensor_rate.png)

The virtual IMU generally helped motion estimation at moderate/high sampling rates. The **50 Hz IMU** experiment measured approximately **0.0534 m/s velocity error** and **0.8045 m/s² acceleration error**, compared with the video-only baseline of **0.0808 m/s** and **1.6999 m/s²**. The video-only baseline still had a lower mean position error (**1.706 cm**) than the 50 Hz IMU configuration (**1.788 cm**). Benefits diminished at very low IMU rates.

### Figure 5 — Error versus added latency

![Error versus sensor latency](../results/week8/deliverable/05_error_vs_latency.png)

Sensor timing matters as much as sampling frequency. In the 50 Hz IMU latency experiment, **0 ms** added delay gave approximately **0.0534 m/s** mean velocity error, versus **0.1493 m/s** with **5 ms** delay. The sensitivity is not strictly monotonic at every tested delay, likely because samples shift between discrete alignment points; it should not be described as a smooth linear trend.

## 5. Other Week 8 experiments

- **Missing frames:** At 20% loss, burst losses produced higher mean position error (**2.64 cm**) than randomly missing frames (**2.34 cm**) in the tested conditions.
- **Camera angle:** The 45° camera was the strongest position-reconstruction view in the camera-angle experiment (**about 1.89 cm** mean position error), supporting camera placement as a major observability variable.
- **Occlusion:** Tests were conducted with occlusion configurations; their quantitative results remain in `results/week8/occlusion/` and are not combined with the six-row benchmark.
- **Sensor noise:** Noise sensitivity was evaluated separately; its results remain in `results/week8/sensor_noise/sensor_noise_results.csv`.
- **Pristine versus INSIGHTS:** Replay and image alignment verified all 100 steps. Outside the overlay region, the matched images showed **MAE 6.1673** and **PSNR 28.4504 dB**. Reference-assisted overlay/color correction was investigated diagnostically but is **not** labeled as raw INSIGHTS RGB in the final benchmark.

## 6. Technical challenges and fixes

1. **Recording/frame alignment:** The INSIGHTS screen recording included material outside the 100-step simulation. We extracted the simulation view, aligned recorded frames to the 100 pristine reference steps, and independently checked step matches.
2. **Ground-truth verification:** Replaying the saved benchmark actions against the pristine reference reproduced the frames and physical trajectory, creating a defensible ground-truth CSV.
3. **Mean error versus RMSE:** Earlier experiments stored mean Euclidean error. We calculated actual 3D vector RMSE for the required final comparison rather than relabeling mean error.
4. **IMU replay mismatch:** The first virtual IMU replay diverged by about **0.000688 m** at step 2. Reproducing the original `env.render()` call after each action restored exact benchmark trajectory alignment; the corrected replay passed and saved 401 IMU samples.
5. **Action indexing:** The action immediately before observation step `s` is `actions[s-1]`. This was checked against stored trajectory observations before training the action-aware models.
6. **Fair model comparison:** Pristine RGB was reevaluated with the same video-only checkpoint used for INSIGHTS RGB, and all four INSIGHTS conditions were evaluated against identical benchmark ground truth.

## 7. Conclusions

Week 8 shows that **physical observability is task-dependent**. More information does not guarantee uniformly lower error across all state quantities. In this benchmark, recorded actions and virtual IMU measurements strongly improved **velocity and acceleration reconstruction**, while **absolute 3D position accuracy remained best with RGB alone** among the trained INSIGHTS variants. Camera quality, frame rate, resolution, compression, sample rate, and synchronization all affect the recoverability of physical state.

**Main limitation:** Orientation was outside the trained model output and could not be evaluated. The six-configuration analysis uses one replay benchmark, with separately trained model variants. Follow-up work should test additional seeds, quantify variability, and evaluate orientation if it becomes a required state variable.

## 8. Reproducibility and saved artifacts

**Final outputs**

- `results/week8/deliverable/week8_six_configuration_rmse.csv`
- `results/week8/deliverable/01_error_vs_fps.png`
- `results/week8/deliverable/02_error_vs_resolution.png`
- `results/week8/deliverable/03_error_vs_compression.png`
- `results/week8/deliverable/04_error_vs_sensor_rate.png`
- `results/week8/deliverable/05_error_vs_latency.png`

**Supporting artifacts**

- `results/week8/insights_vs_pristine/benchmark_ground_truth.csv`
- `results/week8/insights_vs_pristine/benchmark_imu_100hz.csv`
- `results/week8/insights_vs_pristine/benchmark_imu_windows_100hz.npz`
- `results/week8/insights_vs_pristine/benchmark_four_model_rmse.csv`
- `results/week8/sensor_sampling/models/video_only_model.pt`
- `results/week8/sensor_sampling/models/video_imu_model.pt`
- `results/week8/sensor_sampling/models/video_actions_model.pt`
- `results/week8/sensor_sampling/models/video_actions_imu_model.pt`

**Relevant scripts**

- `scripts/evaluate_week8_insights_vs_pristine.py`
- `scripts/record_week8_benchmark_imu.py`
- `scripts/build_week8_benchmark_sensor_windows.py`
- `scripts/evaluate_week8_benchmark_imu.py`
- `scripts/train_week8_action_models.py`
- `scripts/evaluate_week8_action_models.py`
- `scripts/finalize_week8_comparison.py`
- `scripts/generate_week8_final_plots.py`

**Run provenance:** Benchmark seed 42, 25 Hz simulation control, 100 Hz virtual IMU. Record the exact Git commit, package versions, and execution date from the local project environment if those are required for submission; these were not captured in the output shown here.
