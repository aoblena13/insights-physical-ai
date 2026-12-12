# Week 10 Notes — Answer the INSIGHTS Question

**Goal:** Synthesize the experiments into evidence-backed conclusions about what physical information video contains, what it loses, and which additional signals INSIGHTS should capture.

*Recap based on the three final deliverables prepared December 8, 2026. Day headings group analyses by topic; exact daily chronology is not verified.*

## Day 1 — Analyze what video can tell us

**What I worked on**
- Consolidated the six-configuration physical-state reconstruction benchmark.
- Reviewed frame rate, camera viewpoint, occlusion, missing frames and sensor latency experiments.

**What I learned**
- 25 FPS performed best among the tested rates of 5–25 FPS; this does not establish a universal minimum or optimum.
- The 45-degree camera view gave the best overall reported errors in the camera-angle experiment, although camera effects and model-training effects were not fully isolated.
- At nominal 20% loss, bursty missing frames caused larger errors than random loss.

## Day 2 — Identify what video loses and what extra signals add

**Final six-configuration benchmark**

| Configuration | Position RMSE (cm) | Velocity RMSE (m/s) | Acceleration RMSE (m/s²) |
|---|---:|---:|---:|
| Perfect State | 0.0000 | 0.0000 | 0.0000 |
| Pristine RGB | 10.8026 | 0.7056 | 21.8445 |
| INSIGHTS RGB | 11.2416 | 0.7117 | 21.8299 |
| INSIGHTS RGB + Actions | 11.8423 | 0.3433 | 9.9129 |
| INSIGHTS RGB + IMU | 11.9700 | 0.4911 | 13.8175 |
| INSIGHTS RGB + Actions + IMU | 12.1098 | 0.2815 | 8.8492 |

**What I learned**
- Actions and IMU together reduced velocity RMSE by about 60.5% and acceleration RMSE by 59.5% relative to INSIGHTS RGB alone, while position RMSE increased by 7.7%.
- Orientation, object-position reconstruction and event-timing reconstruction were not measured in this benchmark.
- Sensor arrival latency is not the same as clock-offset error; no exact synchronization tolerance was established.
- Week 9 control results used some privileged inputs and cannot be described as fully video-only autonomy.

## Day 3 — Design the physical data schema

**What I worked on**
- Proposed a hardware-agnostic physical data schema v0.1 covering RGB, actions, IMU, pose, joints, depth, forces/contact, events and ground truth.
- Specified episode and stream identifiers, sequence numbers, timestamps, clock domains, calibration, units, coordinate frames and provenance.
- Distinguished sample acquisition time from arrival time and privileged simulator state from deployable sensor inputs.

**Biggest takeaway**
- A useful dataset needs both measurements and enough metadata to interpret and synchronize them. The schema is a proposal, not a validated production implementation.

## Day 4 — Determine the minimum viable physical capture envelope

**What I worked on**
- Measured existing recording bandwidth across 200 episodes and 528.52 seconds.
- Ranked additional signals by supported benefit, storage cost and integration feasibility.

| Existing stream | Measured on-disk bandwidth (B/s) |
|---|---:|
| RGB video (25 FPS) | 85,440.90 |
| Actions (25 Hz) | 448.44 |
| Virtual IMU CSV (100 Hz) | 13,222.12 |

**What I learned**
- Actions added about 0.52% of video bandwidth and gave substantial improvements in motion estimation.
- IMU supplied complementary motion information.
- Pose, full joint state and depth are proposed additions, not experimentally established accuracy improvements.

## Day 5 — Finalize deliverables and conclusions

**What I worked on**
- Prepared the three final research documents, preserving distinctions between measured findings, estimates and proposed capabilities.

**Files created**
- `01_physical_state_reconstruction_benchmark.md`
- `02_physical_data_schema_v0_1.md`
- `03_minimum_viable_physical_capture_envelope.md`
- `README.md` (Week 10 deliverables guide)

## Week 10 — Overall reflection

**Final recommendation:** Start with timestamped RGB at 25 FPS and actions at 25 Hz for the current simulator. Add virtual IMU at 100 Hz as the tested starting point. Consider real pose, joint state and depth or a second camera where justified by hardware and further experiments.

**Most important takeaway:** More available information does not necessarily improve every physical-state quantity. The strongest evidence supports using action and inertial data to improve estimates of motion, while position estimation and unmeasured state quantities need further investigation.

**Remaining work:** Validate the schema in production, isolate action-history effects in control, test clock offset separately from delivery latency, evaluate orientation/object state and geometric sensors, and remove privileged controller inputs before claiming autonomous video-based control.
