# INSIGHTS Physical Data Schema v0.1

**Version:** `0.1.0` — proposed interoperable capture schema  
**Prepared:** 2026-12-08  
**Status:** Design proposal; not yet implemented or validated as a production serialization protocol

## 1. Purpose and design rules

One representation for synchronized physical-AI datasets that can capture **video, commands, inertial readings, pose, joint states, depth, contacts/forces, ground-truth simulator state, and events**, without embedding assumptions specific to FetchPickAndPlace.

Principles:

1. Every observation has **what was measured, when it happened, where it was measured, how it was obtained, and in what units**.
2. Keep **sensor measurement time** separate from **data arrival time**; keep command issue time separate from effective actuation time when available.
3. Distinguish **observed physical sensors**, **controller commands**, **derived estimates**, **simulator privileged state**, and **human annotations**.
4. Missing values must be explicitly missing (`null` / absent), never silently zero.
5. Include enough metadata to reproduce time alignment and resolve coordinate-frame transforms.
6. Avoid forcing all streams to one rate; sensor frequencies can differ.

## 2. Proposed portable directory structure

```text
recording_<episode_id>/
  manifest.json                 # task, run, clock and provenance metadata
  calibrations.json             # camera intrinsics, extrinsics, sensor frames
  streams/
    camera_front.jsonl          # per-frame timestamps and payload references
    actions.jsonl               # commands with issue/applied times
    imu.jsonl                   # inertial samples
    end_effector_pose.jsonl     # optional measured/derived 6-DoF pose
    joint_state.jsonl           # optional full joint positions/velocities
    depth.jsonl                 # optional per-frame depth references
    events.jsonl                # optional grasp/contact/task annotations
    sim_ground_truth.jsonl      # OPTIONAL; privileged, exclude as RGB input
  payloads/
    video_front.mp4
    depth_front.*               # chosen documented depth encoding
```

JSON Lines is an **illustrative interchange format**. A more compact binary format can be chosen for production if it retains identical fields and units.

## 3. Required episode manifest fields

| Field | Type / example | Meaning |
|---|---|---|
| `schema_version` | `"0.1.0"` | Schema revision |
| `episode_id` | string | Unique recording identifier |
| `environment` | string | Device/task/simulator description; not fixed to Fetch |
| `recording_start_time` | ISO 8601 or null | Wall-clock reference, if available |
| `clock_domain` | string | Shared monotonic or simulator clock ID |
| `time_unit` | `"ns"` | Nanoseconds for **representation**, not an accuracy claim |
| `sensor_inventory` | array | Stream IDs, kinds, nominal rates, declared units |
| `coordinate_frames` | array | Named frames and transform relations |
| `calibration_ref` | path or null | Calibration snapshot, optional for unsupported sources |
| `software_versions` | object | Simulator, collector, model versions |
| `episode_split` | string or null | Train/validation/test; prevent leakage |
| `source_provenance` | object | Physical vs simulated and privileged-data flags |

## 4. Required common sample envelope

| Field | Required? | Semantics |
|---|---|---|
| `schema_version` | yes | `"0.1.0"` |
| `episode_id` | yes | Which recording |
| `stream_id` | yes | Stable source channel |
| `sequence_id` | yes | Monotonic integer within stream, identifies gaps/duplicates |
| `kind` | yes | `image`, `action`, `imu`, `pose`, `joint_state`, `depth`, `force`, `contact`, `event`, `state` |
| `sample_time_ns` | yes | Timestamp of image capture, measurement, or defined command event |
| `clock_id` | yes | Clock domain used by the timestamp |
| `arrival_time_ns` | optional | Time data reached recording/processing system; may differ from sample time |
| `frame_id` | optional | Named geometric frame (e.g. `camera_front_optical`, `robot_base`) |
| `provenance` | yes | `physical_sensor`, `controller_command`, `derived_estimate`, `sim_privileged`, or `annotation` |
| `privileged` | yes | Boolean: unavailable from permitted runtime inputs? |
| `valid` | yes | Boolean; false samples carry a reason |
| `payload` / `payload_ref` | one required | Inline values or file reference; include unit/encoding metadata |

For a command, add `command_issued_ns` and `command_applied_ns` when available. For cameras with exposure intervals, retain exposure start/end if known. Timebases that differ require explicit clock-offset/drift calibration with uncertainty; simply using nanosecond fields does **not** ensure synchronized sensors.

## 5. Payload definitions by signal

| Signal | Required payload content | Units / notes |
|---|---|---|
| RGB | Width, height, color format, compression codec, frame/payload reference | Timestamp each source frame, not only MP4 container |
| Actions | Named/ordered command vector, command space, reference frame, issue/apply time | Declare whether units are normalized, m/s, radians, etc. |
| IMU | `ax, ay, az, gx, gy, gz`; optional gravity removal/bias metadata | Calibrated units `m/s²`, `rad/s` only after generator/sensor verified |
| Pose | Position `[x,y,z]`, orientation quaternion `[x,y,z,w]`, reference frame | Position m; unit quaternion; specify transform direction |
| Joint state | Joint names, positions, velocities, optional effort and validity masks | Position rad or m by joint; velocities rad/s or m/s |
| Depth | Width, height, depth encoding, unit/scale, invalid-pixel convention | e.g. uint16 millimeters with declared scale; intrinsics and alignment |
| Force / contact | Wrench or contact indicator, site and frame, confidence where estimated | N, N·m; **optional** if hardware lacks it |
| State / ground truth | Named ground-truth quantities with source and privileged flag | Not a sensor just because recorded in simulation |
| Event | Event name, timestamp or onset/offset, detection source, confidence | e.g. contact, grasp, release, success; annotate separately |

## 6. Illustrative records — hypothetical, not measured data

```json
{"schema_version":"0.1.0","episode_id":"demo-001","stream_id":"front_rgb","sequence_id":42,"kind":"image","sample_time_ns":1680000000,"clock_id":"sim_clock","arrival_time_ns":1691000000,"frame_id":"front_optical","provenance":"physical_sensor","privileged":false,"valid":true,"payload_ref":"payloads/front_000042.jpg","payload":{"width":480,"height":480,"format":"rgb8"}}
{"schema_version":"0.1.0","episode_id":"demo-001","stream_id":"robot_action","sequence_id":42,"kind":"action","sample_time_ns":1680000000,"clock_id":"sim_clock","frame_id":"robot_base","provenance":"controller_command","privileged":false,"valid":true,"payload":{"values":[0.1,0.0,0.0,1.0],"names":["dx","dy","dz","gripper"],"unit":"normalized_command","command_issued_ns":1680000000,"command_applied_ns":1681000000}}
```

The numbers and command names above are examples only. Real control semantics must be taken from the device's action-space definition; there is no universal four-value robot command.

## 7. Mapping current Week 9 recordings to v0.1

| Current file / field | Proposed v0.1 mapping | Important caution |
|---|---|---|
| `video.mp4` | RGB payload, frame records with capture times | MP4 frame time ≠ guaranteed true sensor acquisition time |
| `actions.npy` | `action` stream, 25 Hz | Record semantics/units and command timing |
| `imu_100hz.csv`: `timestamp, ax, ay, az, gx, gy, gz` | `imu` stream, 100 Hz | Virtual IMU; validate physical interpretation and coordinate frame |
| `states.csv`: `observation_0..2` | gripper position | Simulator/privileged state; not a physical external pose sensor |
| `states.csv`: `observation_3..5`, `11..13` | object position and rotation | The 3-value rotation convention must be documented |
| `states.csv`: `observation_9..10`, `23..24` | gripper finger positions/velocities | Not full robot-arm joint state |
| `states.csv`: remaining `observation_*` | relative position, object/hand velocities | Use a named mapping based on simulator `_get_obs()` |
| `achieved_goal_*`, `desired_goal_*` | goal/ground truth | Privileged task signals; keep separate from reconstruction inputs |
| `step`, `phase`, `reward`, `is_success`, `outcome.json` | episode/event metadata | Do not leak as sensor input unless explicitly allowed |

Actual simulator concatenation order, verified from `_get_obs()`:

```text
0:3   grip_pos               3:6   object_pos
6:9   object_rel_pos         9:11  gripper_state
11:14 object_rot             14:17 object_velp
17:20 object_velr            20:23 grip_velp
23:25 gripper_vel
```

No full 6-DoF gripper pose or full arm joint state is present in those 25 observation values.

## 8. Basic validation checks

- Reject duplicate `(episode_id, stream_id, sequence_id)` tuples; flag missing sequence numbers and unexpected timestamp gaps.
- Check `sample_time_ns` monotonic within stream unless clock reset explicitly declared.
- Validate shape/dtype, numeric finiteness, declared units, and coordinate frames.
- Require valid transforms and camera calibration for cross-view or RGB-depth reconstruction.
- Keep **privileged sources out of benchmark model inputs**; include explicit model input allowlist and split manifests.
- Maintain both acquisition and arrival timestamps where possible; record clock calibration quality and uncertainty.
- Record compression settings, dropped frames, sensor saturation, missing depth pixels, and IMU-bias quality.
- Use a manifest-level checksum or hashes for referenced payload files if data integrity matters.

## 9. Open questions for v0.2

Full-camera timestamp extraction; simulator-to-hardware clock mapping; verified virtual-IMU units; gripper/object orientation convention; arm joint API and count; multi-camera intrinsic/extrinsic calibration; force/contact interface; efficient production storage (e.g. binary columnar/chunked) and consistent timestamp overhead. These remain unverified and should not be presented as implemented.
