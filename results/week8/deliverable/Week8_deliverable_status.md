# Week 8 Deliverable — Provisional

## Required capture configuration comparison

**Important:** previously reported experiment values are mean 3D Euclidean errors, not RMSE. The required RMSE values are not available from aggregate means and must be recalculated from individual prediction errors.

| Capture configuration | Position RMSE | Velocity RMSE | Acceleration RMSE | Orientation error |
|---|---|---|---|---|
| Perfect State | 0 (ideal reference by definition) | 0 (ideal) | 0 (ideal) | 0 (ideal) |
| Pristine RGB | Pending | Pending | Pending | Not measured |
| INSIGHTS RGB | Pending | Pending | Pending | Not measured |
| INSIGHTS RGB + Actions | Pending | Pending | Pending | Not measured |
| INSIGHTS RGB + IMU | Pending | Pending | Pending | Not measured |
| INSIGHTS RGB + Actions + IMU | Pending | Pending | Pending | Not measured |

## Experiment 10 diagnostics — mean Euclidean error, NOT RMSE

| Image condition | Position (cm) | Velocity (m/s) | Acceleration (m/s²) |
|---|---:|---:|---:|
| Pristine original | 6.5849 | 0.6472 | 19.8270 |
| Pristine masked | 11.3607 | 0.6662 | 19.8487 |
| INSIGHTS masked | 10.5836 | 0.6709 | 19.9097 |
| INSIGHTS reference-overlay-patched | 8.4267 | 0.6571 | 19.8272 |
| INSIGHTS reference-overlay-patched and color-corrected | 6.2349 | 0.6557 | 19.7932 |

**Caution:** The last two INSIGHTS conditions use reference pixels and are diagnostics, not independent INSIGHTS-only capture conditions. The original-camera model performed poorly on this benchmark even using pristine input. This limits broader conclusions.

## Image quality

- Pristine PNG vs pristine MP4: MAE 1.5532; PSNR 37.9617 dB.
- Pristine PNG vs INSIGHTS: MAE 6.1673; PSNR 28.4504 dB.
- Fixed BGR correction `(0, 13, 7)` reduced INSIGHTS MAE to 3.5440 across 100 matched frames (42.54% lower). This correction was developed from pristine reference imagery.

## Requested plots

All plots show *mean Euclidean 3D position error (cm)*, **not RMSE**; experiments differ in setups and should not be interpreted as a single six-configuration head-to-head comparison.

- `01_error_vs_fps.png`: 5 FPS 4.4609 cm; 25 FPS 2.2664 cm.
- `02_error_vs_resolution.png`: 80x80 pixels 7.4488 cm; 480x480 pixels 2.2664 cm.
- `03_error_vs_compression.png`: CRF 18 2.4821 cm; CRF 42 7.0033 cm.
- `04_error_vs_sensor_rate.png`: Full measured sweep (video + IMU): 1 Hz 2.0060 cm; 5 Hz 1.7476 cm; 10 Hz 1.7780 cm; 25 Hz 1.7591 cm; 50 Hz 1.7875 cm; 100 Hz 1.7939 cm. Video-only baseline 1.7059 cm is shown as a separate reference condition.
- `05_error_vs_latency.png`: 0 ms 1.7875 cm; 5 ms 2.0206; 10 ms 2.0206; 25 ms 1.7633; 50 ms 2.0487; 100 ms 2.1711.

## Still required for final deliverable

1. Compare all six capture configurations on a common episode/test set; compute true position, velocity, and acceleration RMSE from per-sample residuals.
2. IMU sampling-rate plot completed using all six measured rates; no additional sweep is needed.
3. Add an orientation estimator and its angular error measure; the examined temporal model outputs only 3D position and 3D velocity, not orientation.
4. Avoid treating reference-assisted image corrections as deployable INSIGHTS observations.
