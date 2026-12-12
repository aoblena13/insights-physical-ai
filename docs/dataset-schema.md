# Dataset schema

Status: documented observed artifacts and proposed future format; actual serializers have not been audited.

## Existing artifacts

| Artifact | Role |
|---|---|
| `results/benchmark_actions.npy` | Saved benchmark control commands |
| `results/benchmark_timestamps.csv` | Benchmark timing/state log |
| `results/week5/dataset/episode_*.npz` | Episode data; exact keys require inspection |
| `results/week7/dataset_splits.json` | Episode split record |
| Week 9 `video.mp4` | RGB recording (480×480, 25 FPS) |
| Week 9 `actions.npy` | Control commands at 25 Hz |
| Week 9 `imu_100hz.csv` | Virtual IMU stream at 100 Hz |
| Week 9 `states.csv` | Privileged simulator state and task metadata |
| Week 9 `outcome.json` | Episode outcome metadata |

Keep episode identity, seed, source timestamps, units, coordinate frames, validity and provenance with the data. Separate privileged labels from available inference inputs. Split by episode to limit leakage.

## Proposed interoperable schema

See [Physical Data Schema v0.1](insights_week10_deliverables/02_physical_data_schema_v0_1.md) for detailed fields, timestamps, signal payloads and provenance. It is a design proposal, not a verified implementation. Exact current column names, NPZ keys and serialization contracts must be checked against the actual files before writing loaders.
