# Results index

Status: summary of reported results, not an independent rerun.

## Week 8 six-configuration benchmark

| Configuration | Position RMSE (cm) | Velocity RMSE (m/s) | Acceleration RMSE (m/s²) |
|---|---:|---:|---:|
| Perfect State (ideal reference) | 0 | 0 | 0 |
| Pristine RGB | 10.8026 | 0.7056 | 21.8445 |
| INSIGHTS RGB | 11.2416 | 0.7117 | 21.8299 |
| INSIGHTS RGB + Actions | 11.8423 | 0.3433 | 9.9129 |
| INSIGHTS RGB + IMU | 11.9700 | 0.4911 | 13.8175 |
| INSIGHTS RGB + Actions + IMU | 12.1098 | 0.2815 | 8.8492 |

Actions and IMU improved motion estimates but worsened position RMSE relative to RGB alone. Orientation, object position and event-timing errors were not measured in this comparison. See [Physical-state reconstruction benchmark](insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md) for sensitivity studies; their mean errors are not interchangeable with these RMSEs.

## Week 9 control

V2 RGB estimator: 80/100 successes on seeds 2000–2099. V3 RGB + action history: 95/100 on the same seeds and 91/100 on seeds 2100–2199. Model/training differences prevent attributing the entire gain to actions. Object and goal information remained privileged, and the first three steps used true gripper state.

## Final deliverables

- [Physical-state reconstruction benchmark](insights_week10_deliverables/01_physical_state_reconstruction_benchmark.md)
- [Physical data schema](insights_week10_deliverables/02_physical_data_schema_v0_1.md)
- [Minimum viable physical capture envelope](insights_week10_deliverables/03_minimum_viable_physical_capture_envelope.md)

The capture recommendation prioritizes timestamped RGB and actions, then IMU. Pose, full joint state and depth are proposed additions, not measured performance gains.
