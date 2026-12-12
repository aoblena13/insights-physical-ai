# Insights Physical AI

## Central Question

What information does a physical-AI model need that ordinary video does not contain, and what is the smallest, cheapest data package Insights could capture to provide that information?

## Project overview

This internship investigates physical-state observability in the Gymnasium Robotics FetchPickAndPlace-v4 simulation. It compares RGB video alone with video supplemented by action commands, virtual IMU measurements, or both. Ground-truth simulator state provides the reference for evaluation. The project also tests how estimated state affects a robot controller.

## Environment and setup

The project was developed using Windows and Miniforge with Python 3.11. Run the following in Miniforge Prompt from the repository root (create the environment only if needed):

```cmd
conda create -n insights-physical-ai python=3.11 -y
conda activate insights-physical-ai
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.validation.verify_install
```

The dependency list preserves the recorded package versions except for the machine-specific packaging entry and a Windows platform marker for pywinpty. Installation in a fresh environment has not been verified. PyTorch installation may depend on the available CPU/GPU build. The import check is not a full simulation or reproduction test.

## Repository layout

```text
configs/       Recorded experiment settings (documentation only)
data/          Raw and processed data
docs/         Research documentation and weekly notes
scripts/       Experiment entry points
src/           Reusable simulation, sensor, reconstruction and evaluation code
notebooks/     Exploratory notebooks
models/        Generated models, if present
results/       Experimental outputs and checkpoints
insights_demo/ Demonstration and associated assets
```

## Research workflow

| Weeks | Focus |
|---|---|
| 1–4 | Simulation, ground truth, sensor models, synchronization and video capture |
| 5–6 | Oracle demonstrations and physical-state reconstruction |
| 7 | Single-frame and temporal vision models |
| 8 | Capture degradation and multimodal observability benchmark |
| 9 | Teacher evaluation and perception-based control |
| 10 | Research synthesis and capture recommendations |

Selected experiment entry points (run from repository root; consult scripts and notes for prerequisites and existing outputs before rerunning):

- `scripts/dataset/generate_week5_dataset.py` — oracle demonstration generation.
- `scripts/evaluation/compare_week7_models.py` — model comparison.
- `scripts/evaluation/finalize_week8_comparison.py` — final benchmark comparison.
- `scripts/evaluation/evaluate_week9_teacher.py` — privileged oracle evaluation.
- `scripts/evaluation/evaluate_week9_vision_v3.py` — perception-control evaluation.

Do not overwrite original results. Use a separate working copy for reproduction runs. Large datasets and model checkpoints may need to be transferred separately from Git. YAML files in `configs/` document the settings; the current Python scripts do not automatically load them.

## Key reported findings

In the Week 8 benchmark, INSIGHTS RGB alone had position RMSE of 11.2416 cm, velocity RMSE of 0.7117 m/s and acceleration RMSE of 21.8299 m/s². Adding both actions and IMU yielded 12.1098 cm, 0.2815 m/s and 8.8492 m/s² respectively. Thus additional signals improved motion estimates in this experiment but did not improve position RMSE.

In Week 9, the V2 RGB estimator achieved 80/100 successes; V3 RGB plus action history achieved 95/100 on the same seeds and 91/100 on separate seeds. Model differences prevent attributing the entire improvement to action history. The controller retained privileged object and goal information and used true gripper state during the first three steps. These results are not a demonstration of fully vision-only autonomy.

The above measurements are reported experimental results, not independently rerun for this README. See the linked reports for conditions, limitations and metrics. Orientation, object position and event timing were not measured in the six-configuration comparison.

## Documentation

- [Architecture](docs/architecture.md)
- [Concepts](docs/concepts.md)
- [Dataset schema](docs/dataset-schema.md)
- [Experiment protocol](docs/experiment-protocol.md)
- [Results index](docs/results.md)
- [Weekly notes](docs/weekly-notes/)
- [Physical-state reconstruction benchmark](docs/insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md)
- [Configuration notes](configs/README.md)

### Final deliverables

1. [Physical-state reconstruction benchmark](docs/insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md)
2. [Physical data schema v0.1](docs/insights_week10_deliverables/02_physical_data_schema_v0_1.md)
3. [Minimum viable physical capture envelope](docs/insights_week10_deliverables/03_minimum_viable_physical_capture_envelope.md)

The proposed capture priority is timestamped RGB and actions, followed by IMU. Additional signals such as depth and full joint state remain proposals rather than demonstrated improvements.
