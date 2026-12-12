# Project architecture

Status: retrospective overview based on weekly notes and final reports; not an audited import/dependency map.

## Pipeline

FetchPickAndPlace-v4 (MuJoCo) → scripted oracle and recorded actions → simulator ground truth and pristine RGB → INSIGHTS capture and frame alignment → physical-state reconstruction → evaluation → estimated-state controller.

Virtual IMU supplies an additional synchronized stream. Ground truth provides supervision and evaluation, not a permitted video-only inference input. The Week 9 controller retains privileged object and goal information and uses true gripper state for its first three steps.

## Repository navigation

- `scripts/` and `src/`: implementation; exact entry points and dependencies require code review.
- `data/`: raw and processed recordings/telemetry.
- `results/`: saved experiment outputs, including Week 5 episodes, Week 6 reconstruction, Week 7 models and Week 8/9 benchmarks.
- `docs/weekly-notes/`: weekly records.
- [Physical-state reconstruction benchmark](insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md): benchmark setup and results.
- [Final deliverables](insights_week10_deliverables/README.md): research synthesis and proposed capture design.

## Data flow and timing

Nominal simulator control frequency 25 Hz; benchmark pristine RGB 480×480; virtual IMU 100 Hz in Week 8. Match recorded images to simulation steps, synchronize action history and sensor readings, and avoid future samples. Four-frame RGB features support temporal estimates of gripper position and velocity; acceleration is derived from successive velocities.
