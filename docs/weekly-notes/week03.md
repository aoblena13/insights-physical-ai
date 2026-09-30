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

\- `scripts/run\_scripted\_robot.py`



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
- Created `scripts/test_imu_noise.py` to verify noise can be applied to VirtualIMU measurements.
- Created `scripts/compare_noise_levels.py` to evaluate 100 noisy measurements at each noise level.
- Verified that the mean remained close to the true acceleration of 1.0 m/s² while standard deviation increased with noise level:
  - Clean: 0.0000
  - Low: 0.0098
  - Medium: 0.0476
  - High: 0.1067
- Created `scripts/plot_noise_levels.py`.
- Created `results/noise_distribution.png` showing the increasing measurement spread as noise increases.

#### Key takeaway

Gaussian noise changes the sensor measurement, not the underlying simulated motion. Increasing the noise standard deviation increases the spread of measurements around the true value.


### Day 4 - Sensor Bias and Drift

- Created `src/sensors/bias.py`.
- Implemented constant accelerometer and gyroscope bias.
- Added configurable bias drift rates.
- Created `scripts/test_bias.py` to verify that bias gradually changes over time.
- Verified accelerometer drift from 1.001 to 1.010 m/s² over 1 second using a 0.01 m/s²/s drift rate.
- Verified gyroscope drift using a separate 0.005/s drift rate.
- Created `scripts/test_sensor_stack.py` to combine Gaussian noise with bias/drift.
- Created `scripts/plot_sensor_stack.py`.
- Created `results/sensor_stack.png`.
- Demonstrated that Gaussian noise causes rapid random variation while bias drift creates a slowly changing measurement baseline.

#### Key takeaway

Noise and bias/drift represent different sensor imperfections. Noise produces random measurement variation, while bias drift produces a slowly changing systematic error. Combining them creates a more realistic virtual sensor measurement.


\## Day 5



\### What I Did



\### Key Concepts I Learned



\### Problems / Challenges



\### Files Created / Modified



\### Biggest Takeaway



\---



\# End-of-Week Reflection



\## What I Can Do Now That I Couldn't Do Before



\## Most Important Concepts



\## Questions / Things to Review



\## Next Week

