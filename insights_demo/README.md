# INSIGHTS Physical AI — Week 6 Day 5 Updated Demo

**Research question:** How much of the true physical state can we reconstruct from each level of information?

A keyboard-controlled, 13-screen demo built from the actual INSIGHTS episode video, gripper-tracking graphs, and the Week 6 Day 5 evaluation results. It compares four information levels plus the **calibrated video + actions** improvement as a separate method.

## Run in Miniforge Prompt (Windows)

Extract this ZIP into `C:\Projects\insights-physical-ai` so it contains `insights_demo\insights_demo.py`. When prompted, replace the older `insights_demo` folder files.

```bat
conda activate insights-physical-ai
cd /d C:\Projects\insights-physical-ai
python insights_demo\insights_demo.py --check
python insights_demo\insights_demo.py
```

Controls: **Space/Right** next, **Left** previous, **P** pause video, **Q/Esc** quit. **R** optionally replays Week 5 saved commands in MuJoCo, if the episode and simulator are available.

To export slides as PNG images (without launching a graphical window):

```bat
python insights_demo\insights_demo.py --export-previews insights_demo\previews
```

Requirements: `numpy`, `opencv-python`, already installed in the project's environment. No new training required. The saved video is included.

## Benchmark source and units

The demo first looks for your **live** `results\week6\benchmark_results.csv`, saved by `evaluate_week6.py`. If that file is absent, it uses the bundled `insights_demo\demo_assets\benchmark_results.csv` snapshot transcribed from the Week 6 Day 5 console output on November 12, 2026. **It displays saved measurements rather than recalculating them.**

| Experiment | Input condition | Position MAE | Velocity MAE | Acceleration RMSE |
|---|---|---:|---:|---:|
| Video only | Level 1 | 106.95 mm | 0.16766 m/s | 3.40565 m/s² |
| Video + Actions | Level 2, basic actions | 60.02 mm | 0.10338 m/s | 2.88400 m/s² |
| Video + IMU | Level 3, virtual acceleration | 756.41 mm | 0.56262 m/s | 3.64706 m/s² |
| Video + Actions + IMU | Level 4, **basic** fusion | 272.55 mm | 0.19462 m/s | 2.34173 m/s² |
| Calibrated Fusion | **Calibrated** video + actions | 7.14 mm | 0.04827 m/s | 2.59157 m/s² |

Position RMSE, velocity RMSE, and acceleration RMSE are also displayed on the slide table. All rows refer to 69 aligned positions for held-out episode 002. Simulation steps 41 and 66 are absent from the aligned reconstruction. Velocity/acceleration are numerical derivatives of aligned XYZ positions that account for the actual step gaps (0.04/0.08 s). They are not separately measured IMU velocity/acceleration observations.

**Important constraints:**

- Low errors with action commands do not demonstrate sufficient information from video alone. Calibration relied on 99 other episodes and a known initial 3D position.
- Level 4 **basic three-input fusion** (272.55 mm) should not be confused with the later calibrated method (7.14 mm). An additional calibrated-actions-only diagnostic previously achieved about 0.4 mm position error, but was not among these five Day 5 benchmark rows.
- Virtual IMU was a simulator-derived, noisy world-frame acceleration proxy—not real mounted hardware or a fully modeled IMU.
- Orientation error and timing error functions exist in `src\evaluation\metrics.py`, but **real reconstructed orientations and matched event timestamps were not available** in this dataset. They are intentionally not reported as zero.
- Results are for one held-out episode using different models and initialization assumptions; they are not universal rankings of the information sources. Before stronger conclusions, confirm the five files have the same step IDs and test additional episodes.

Bundled experimental media: `insights_episode_002.mp4`, `ground_truth_3d_trajectory.png`, `image_space_trajectory.png`, and `alignment_check.png`.
