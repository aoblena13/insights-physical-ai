\# Week 3 — Virtual Sensors



\## Weekly Goal

Build a virtual IMU and begin transitioning from perfect simulator ground-truth data to sensor-style measurements.



\---



\## Day 1 — Perfect Virtual IMU



\### What I Did

\- Created `src/sensors/imu.py`.

\- Created a `VirtualIMU` class.

\- Added IMU measurements to the scripted robot simulation.

\- Used the gripper velocity from `obs\[20:23]`.

\- Calculated acceleration using the change in velocity over time.

\- Used a 25 Hz sampling rate, giving a time step of 0.04 seconds.

\- Generated timestamps for each IMU measurement.

\- Recorded:

&#x20; - `ax`, `ay`, `az` — acceleration

&#x20; - `gx`, `gy`, `gz` — angular velocity

\- Stored each IMU measurement in `imu\_rows`.

\- Converted the measurements into a Pandas DataFrame.

\- Saved the data to:

&#x20; `data/raw/EXP-IMU-001/imu.csv`

\- Verified the output contained 50 rows and 7 columns.



\### Key Concepts I Learned



\#### Virtual IMU

A virtual IMU simulates the measurements that an IMU on a physical robot would produce.



The IMU output currently contains:



`timestamp, ax, ay, az, gx, gy, gz`



\#### Acceleration from Velocity

Acceleration can be estimated using: a = (current velocity - previous velocity) / dt

The IMU therefore needs to remember the previous velocity measurement.

For the first measurement, there is no previous velocity, so acceleration is initialized to zero.



\#### Sampling Rate

The simulation runs at 25 Hz.

dt = 1 / 25 = 0.04 seconds

Therefore, the IMU produces a measurement every 0.04 seconds.



\#### Sensor Data vs. Ground Truth

Ground truth represents what actually happened in the simulator.

Sensor data represents what a robot's sensors would report about what happened.

The virtual IMU begins creating this separation between simulator ground truth and robot sensor measurements.



\### Problems / Challenges

\- I had to make sure `imu\_rows.append(imu\_measurement)` was inside the simulation loop. Otherwise, every simulation step would not be recorded.

\- I initially needed to understand why the IMU stores `previous\_velocity`. It is necessary because acceleration depends on the change between two velocity measurements.

\- The Fetch observation velocity values have simulator-specific scaling, so the current acceleration values should not yet be treated as calibrated physical m/s².

\- For this experiment, gripper angular velocity was set to zero because the scripted motion does not rotate the gripper. This will need to change if rotational motion is introduced.



\### Files Created

\- `src/sensors/imu.py`

\- `data/raw/EXP-IMU-001/imu.csv`



\### Files Modified

\- `scripts/simulation/run\_scripted\_robot.py`



\### Biggest Takeaway

Today I built the bridge between simulation ground truth and virtual sensor data. Instead of only recording what the simulator knows, I can now generate a time-series dataset representing what an IMU attached to the robot would report.



\---



### Day 2 - Sampling Frequency

- Created `src/sensors/sampling.py`.
- Added support for sensor sampling rates of 100, 50, 25, 10, and 5 Hz.
- Created a `SensorSampler` class that determines when a virtual sensor should take a measurement.
- Confirmed MuJoCo physics runs at a 0.002 s timestep (500 Hz), while the high-level Fetch control loop runs at 25 Hz (0.04 s).
- Chose to sample directly from the lower-level MuJoCo simulator instead of interpolating 25 Hz observations.
- Ran multiple virtual sensor clocks against the same MuJoCo trajectory.
- Recorded gripper X position at each sampling frequency.
- Verified expected sample counts over 1 second:
  - 100 Hz: 100 samples
  - 50 Hz: 50 samples
  - 25 Hz: 25 samples
  - 10 Hz: 10 samples
  - 5 Hz: 5 samples
- Created `results/sampling_rate_comparison.png`.
- Observed that lower sampling rates capture less information about fast motion. At 5 Hz, the sensor largely missed the initial transient movement.

#### Key takeaway

The physical trajectory can remain the same while the sensor's sampling frequency changes how much of that motion is observed. Higher sampling rates preserve more detail about fast changes, while lower sampling rates can miss important transient behavior.


### Day 3 - Sensor Noise

- Created `src/sensors/noise.py`.
- Implemented configurable Gaussian noise using NumPy.
- Created separate accelerometer and gyroscope noise controls.
- Added four noise levels: clean, low, medium, and high.
- Created `scripts/validation/test_imu_noise.py` to verify noise can be applied to VirtualIMU measurements.
- Created `scripts/evaluation/compare_noise_levels.py` to evaluate 100 noisy measurements at each noise level.
- Verified that the mean remained close to the true acceleration of 1.0 m/s² while standard deviation increased with noise level:
  - Clean: 0.0000
  - Low: 0.0098
  - Medium: 0.0476
  - High: 0.1067
- Created `scripts/visualization/plot_noise_levels.py`.
- Created `results/noise_distribution.png` showing the increasing measurement spread as noise increases.

#### Key takeaway

Gaussian noise changes the sensor measurement, not the underlying simulated motion. Increasing the noise standard deviation increases the spread of measurements around the true value.


### Day 4 - Sensor Bias, Drift, Quantization, and Integration Drift

- Created `src/sensors/bias.py`.
- Implemented constant accelerometer and gyroscope bias.
- Added slowly changing bias/drift rates.
- Created `scripts/validation/test_bias.py` to verify gradual bias drift.
- Created `src/sensors/quantization.py`.
- Implemented configurable measurement quantization.
- Verified values are rounded to the selected quantization step.
- Created `scripts/validation/test_sensor_stack.py` to combine bias/drift with Gaussian noise.
- Created `scripts/visualization/plot_sensor_stack.py`.
- Created `results/sensor_stack.png`.
- Created `scripts/validation/test_integration_drift.py`.
- Ran a stationary test with a 0.01 m/s² accelerometer bias.
- After 10 seconds, the stationary sensor produced an apparent velocity of 0.10 m/s due entirely to accumulated integration error.

#### Key takeaway

Sensor errors can accumulate. A small accelerometer bias that seems insignificant in one measurement can produce a substantial velocity error when acceleration is integrated over time. Quantization adds another limitation by restricting measurements to discrete values.

### Day 5 - Sensor Communication Effects

- Created `src/sensors/communication.py`.
- Implemented configurable packet loss using `drop_probability`.
- Implemented configurable communication latency using `latency_ms`.
- Implemented timestamp jitter using `timestamp_jitter_ms`.
- Tested 10% packet loss over 1,000 measurements.
- Created `scripts/validation/test_sensor_stream.py` to compare normal and deliberately bad communication conditions.
- Created `scripts/visualization/plot_communication.py`.
- Created `results/communication_normal.png`.
- Created `results/communication_bad.png`.
- Created `scripts/validation/test_complete_sensor.py` to combine sensor imperfections with communication effects.
- Created `scripts/capture/record_sensor_stream.py`.
- Created `results/sensor_stream.csv`.
- Recorded a 100 Hz sensor stream for 2 seconds.
- Received 197 of 200 measurements, giving 1.5% packet loss in this run.
- Measured an average communication delay of 4.985 ms.
- Measured a minimum delay of 2.157 ms and maximum delay of 7.518 ms.
- Measured latency standard deviation of 1.036 ms.

#### Key takeaway

Latency determines how late a measurement arrives, while jitter determines how much that delay varies. Packet loss means some measurements never reach the controller. Even when the sensor values themselves are correct, communication timing and missing measurements affect what information the controller has available and when it has it.


\# End-of-Week Reflection



\## What I Can Do Now That I Couldn't Do Before



\## Most Important Concepts



\## Questions / Things to Review



\## Next Week

