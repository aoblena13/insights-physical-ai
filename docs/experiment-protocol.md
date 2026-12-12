# Experiment protocol

Status: retrospective protocol and reproducibility checklist based on the roadmap and Week 8/10 reports. Not a claim that every historical run followed every item.

## Record each run

Record experiment ID, date, Git commit, simulator settings, seed, camera and sensor settings, model checkpoint, data split, input paths, output paths, metrics and deviations. Preserve failed or invalid experiments and mark the reason. Do not overwrite raw data.

## Benchmark procedure

1. Replay the saved 100-action benchmark with seed 42 at nominal 25 Hz.
2. Match pristine and INSIGHTS frames to simulation steps; verify trajectory and action alignment.
3. Align virtual IMU (100 Hz in the documented benchmark); exclude future measurements.
4. Use checkpoints selected on validation data; evaluate matching temporal windows on the same trajectory. Week 8 reports 97 position/velocity predictions and 96 acceleration estimates.
5. Compute vector RMSE for position, velocity and acceleration. Perfect State is an ideal privileged reference. Mark unavailable quantities as not measured.
6. For sensitivity experiments, record changed factors and fixed conditions; distinguish mean Euclidean error from RMSE and separately trained models from strictly controlled ablations.
7. For control evaluation, document seed groups, success criteria, controller inputs and any privileged initialization.

See [Week 8 report](week08-report.md) and [final benchmark](insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md). Exact runnable commands and dependency versions remain to be verified from source code.
