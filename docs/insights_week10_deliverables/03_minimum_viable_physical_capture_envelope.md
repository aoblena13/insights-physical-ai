# INSIGHTS Minimum Viable Physical Capture Envelope

**Version:** 0.1 — recommended, evidence-ranked capture specification  
**Prepared:** 2026-12-08  
**Status:** Proposed design. Only actions and virtual IMU have direct reconstruction-improvement results in the current benchmark.

## 1. Decision

**Keep one timestamped RGB camera as the baseline.** Add low-bandwidth controller and inertial data first. Capture pose and joints when a real robot provides a legitimate telemetry interface. Add depth when 3D geometry or occlusion is critical and the storage/integration cost is justified.

The requested **five additional signal categories** are listed below. This is a prioritized menu, **not a claim that every robotics platform must capture all five** to qualify as a minimum. Every stream additionally needs source timestamps, sequence IDs, clock identity, provenance, and capture-rate metadata; these are required metadata, not counted as one of the five physical-signal categories.

## 2. Five candidate additional signals

| Priority / signal | Suggested test capture rate | Measured or estimated storage | What it buys | Integration feasibility / evidence |
|---|---|---|---|---|
| **1. Actions / motor commands** | **25 Hz**, matching current control loop | **448.44 B/s measured** for `actions.npy` across 200 episodes | Observes intended control inputs; Week 8 velocity RMSE **0.712 → 0.343 m/s** and acceleration RMSE **21.83 → 9.91 m/s²** vs INSIGHTS RGB | **Low** if commands already accessible. Strong reconstruction evidence; Week 9 control association, but not isolated causally |
| **2. 6-axis IMU** | **100 Hz** initial tested rate, not optimized | **13,222.12 B/s measured** for virtual IMU CSV; raw 6×float32×100 ≈ **2,400 B/s** excluding overhead | Improves movement dynamics; Week 8 velocity RMSE **0.712 → 0.491 m/s**, acceleration **21.83 → 13.82 m/s²** | **Moderate**: sensor mounting, bias calibration, coordinate frames; direct measured reconstruction benefit, **no independent control test** |
| **3. End-effector or tracked-object pose** | **25 Hz** initial proposal (not optimized) | Gripper **position-only** CSV estimate **1,599.35 B/s**; complete 3D+quaternion pose raw payload ≈ **700 B/s** at 25 Hz (7×float32), before metadata | Direct 3D geometry/orientation reference; helps validate vision estimates | **Variable/high**: encoder-derived pose or tracker needed; position in current dataset is **privileged simulator state**, not proven real sensor; pose benefit untested |
| **4. Full robot joint state** | **25–100 Hz** initial proposal (not optimized) | **Not measured.** Illustrative raw 7-joint position+velocity at 100 Hz: **5,600 B/s** excluding metadata (7×2×4×100) | Resolves internal articulation ambiguity, supports kinematic state tracking | **Moderate to high**; depends on robot APIs, joint count, calibration; only two finger positions/velocities are in present dataset; full arm **not evaluated** |
| **5. Depth stream** | **25 FPS** only if needed; rate untested | **Not measured.** Example 480×480×16-bit×25 FPS uncompressed: **11,520,000 B/s** before metadata/compression | Adds per-pixel distance constraints and can reduce monocular depth ambiguity | **High**: sensor, registration, calibration, failure modes, substantial storage; reconstruction/control gain **not tested** |

A **second RGB camera** is a conditional alternative to depth, not a sixth required channel. Comparable MP4 encoding at the same settings might add storage on the order of **85,440.90 B/s**, but that is **an extrapolation from one existing camera**, not a measured second-camera recording. Multi-camera fusion has **not** been tested; the single-view camera-angle test alone does not demonstrate fusion gains.

## 3. Minimum implementation tiers

### Tier A — universally pragmatic starting point

- RGB video with **per-frame acquisition timestamps** and sequence IDs. For the current simulator, use **25 FPS**, because it performed best among 5/10/15/20/25 FPS tests.
- Action stream at control frequency, with command issuance time and actual application time if available. **Do this first** when controller logs are accessible.
- Shared clock identity or calibrated clock transforms; capture and arrival times kept distinct; document jitter, gaps, and provenance.

**Why Tier A?** It is cheap, readily reproducible in this simulator, and is the highest-confidence extra-signal improvement.

### Tier B — dynamic-motion capture

- Add the 6-axis IMU, nominally 100 Hz to match the tested simulated configuration.
- Calibrate bias/axes and identify whether acceleration includes gravity.
- Record sensor loss and availability separately from acquisition timestamps.

**Why Tier B?** IMU improves velocity/acceleration reconstruction. Actual control benefit and optimum sample rate remain unknown.

### Tier C — geometry / articulation upgrades (hardware-dependent)

- Add 6-DoF pose when a *genuine measured or traceable kinematic* pose source is available; preserve whether it is encoder-derived, optical, estimated, or privileged simulator state.
- Add full joint position/velocity stream when robot hardware exposes them.
- Add registered depth **only when geometry/occlusion is a priority and storage budget permits**; evaluate it against a second camera rather than assuming either is better.

**Why Tier C?** These close important measurement gaps but currently lack empirical cost-versus-performance validation on real hardware.

## 4. Measured capture cost on current Week 9 dataset

Based on **200 episodes / 528.52 seconds**, with normalization `sum(on-disk bytes) / sum(number of actions / 25)`:

| Current file | On-disk bandwidth (B/s) | Evidence |
|---|---:|---|
| `video.mp4` (480×480, 25 FPS) | **85,440.90** | Measured |
| `actions.npy` (25 Hz) | **448.44** | Measured |
| `imu_100hz.csv` (100 Hz) | **13,222.12** | Measured |
| Entire `states.csv` | **17,369.40** | Measured, but contains privileged simulator quantities and task metadata |
| `outcome.json` | **119.07** | Measured episode metadata |
| Gripper position + timestamp, standalone CSV | **1,599.35** | **Estimated reserialization** from original simulator data |
| Object position+rotation + timestamp, standalone CSV | **3,225.37** | **Estimated reserialization**, not independent pose tracking |
| Gripper finger position+velocity + timestamp, standalone CSV | **2,246.82** | **Estimated reserialization**, not full arm joints |
| Timestamp-only standalone CSV | **151.21** | **Estimated reserialization** |

The derived CSV groups each contain timestamp columns; **do not sum them as disjoint measured files**. MP4 and NPY/CSV use different encoding overhead. A bytes-per-second ratio alone is not an information-theoretic measure; our efficiency judgment is preliminary because reconstruction scores were from Week 8 while measured storage is from Week 9.

## 5. Ranked information return

1. **Actions — strongest supported return per captured byte.** +Actions reduced velocity RMSE ~51.8%, accel RMSE ~54.6% while adding ~0.52% of the recorded video bandwidth. But it made position RMSE ~5.3% worse, and a stricter controlled ablation is needed to isolate action causality in Week 9 control results.
2. **IMU — directly supported complementary motion information.** +IMU reduced velocity RMSE ~31.0%, accel RMSE ~36.7%. Together with actions, velocity RMSE improved ~60.5% and accel RMSE ~59.5% vs RGB; position worsened in all augmented Week 8 configurations.
3. **Pose — high diagnostic value, not yet measured as an additional nonprivileged sensor.** Direct simulator pose is useful **as ground truth labels**, but should not be counted as an input improvement until an actual sensor/feed is evaluated.
4. **Joint state — strong observability motivation, not yet measured.** Must quantify count, API access, bandwidth, and estimator-control gain.
5. **Depth vs second camera — geometry/visibility candidates, not yet validated.** Choose via pilot, hardware constraints, environmental failure modes, calibration effort, and storage.

Do not report a numeric accuracy lift for pose, joints, depth, or multi-camera fusion until those experiments are run.

## 6. Synchronization and reliability requirements

- Use **timestamps for when the measurement occurred**, rather than processing arrival time; preserve both when possible.
- Timebase and clock calibration must be explicit. The Week 8 delay experiment tested **arrival latency**, not clock-offset alignment. It **did not** establish a ±1, ±5, or ±10 ms synchronization tolerance.
- Record dropped-frame/sample counters, sequence gaps, bursts, calibration version, and sensor validity flags. At nominal 20% loss, bursty frame loss was more damaging than random loss in the tested setup.
- Keep separate true measurement streams from simulated privileged values to prevent benchmark label leakage.
- Declare rate in Hz and actual sample timestamps; use frame rate metadata only as a fallback.

## 7. Integration roadmap and validation gates

| Gate | Acceptance evidence before calling it demonstrated |
|---|---|
| G1: Baseline logging | 25 FPS RGB + 25 Hz actions recorded with timestamps, episode/stream IDs, per-sample integrity checks |
| G2: IMU integration | 100 Hz IMU, axes/units documented, synchronized acquisition timestamps; inspect motion-reconstruction change |
| G3: Real pose/joints | Verify stream source and frame/calibration; no reliance on privileged simulator-only fields at deployment |
| G4: Depth or camera pilot | Matched episodes, identical train/test methodology; measure 3D, occlusion, orientation, and end-task success |
| G5: Timing tolerance | Inject controlled clock offsets/drift independently from delivery delay; measure accuracy and derive permissible tolerance |
| G6: End-to-end blind test | Hold out seeds and tasks; remove privileged gripper bootstrapping and privileged object/goal if claiming video-driven autonomy |

## 8. Final recommendation

**First implement:** timestamped 25 FPS RGB + 25 Hz action commands. **Then add:** 100 Hz IMU as tested. **Add pose and joints** where trustworthy hardware signals exist, and **depth or a second camera** only after a matched information-per-byte and downstream-control evaluation. This is an evidence-ranked path, not a claim that a universal sensor package has been proven.
