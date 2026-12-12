\# Week 6 Notes — Reconstruct Physical State



\*\*Research question:\*\* How much of the true physical state can we reconstruct from each level of information?



\*\*Weekly objective:\*\* Develop methods to reconstruct robot movement using video, action commands, and virtual IMU data, then measure reconstruction accuracy against MuJoCo ground truth.



\## Day 1 — Define Physical-State Quantities



\### What I worked on

\- Identified the physical-state measurements we want to reconstruct:

&#x20; - Position (X, Y, Z)

&#x20; - Velocity

&#x20; - Acceleration

&#x20; - Orientation

&#x20; - Timing

\- Established MuJoCo's internal state as our ground-truth reference.

\- Defined the information levels we would compare: video alone, video + actions, video + IMU, and video + actions + IMU.



\### What I learned

\- Reconstructing a robot's physical state involves more than simply identifying its position.

\- Different information sources provide different measurements, each with limitations.



\### Biggest takeaway

Our objective is to determine how much physical-state information each data source allows us to recover, not just whether a recording looks accurate.



\## Day 2 — Build the Computer Vision Baseline



\### What I worked on

\- Set up a fixed camera in MuJoCo.

\- Used OpenCV template matching to identify and track the gripper housing.

\- Compared detected pixel positions with projected ground-truth positions.

\- Captured and aligned INSIGHTS video frames.



\### Results

\- Successfully tracked the gripper housing across 71 clean reference frames.

\- Achieved an average template-matching confidence score of approximately 0.83.

\- Matched 69 of 71 simulation-step labels in the INSIGHTS recording.



\### Problems I ran into

\- The tracker measured the visible gripper housing rather than the exact gripper position.

\- Steps 41 and 66 were missing from the aligned recording data.

\- Camera perspective made translating image positions into physical coordinates more difficult.



\### Biggest takeaway

Computer vision can track visible robot movement, but converting pixel coordinates into physical positions requires additional information about camera geometry and depth.



\## Day 3 — Reconstruct the Image-Space Trajectory



\### What I worked on

\- Generated the gripper's horizontal and vertical pixel trajectories over time.

\- Compared image-space movement with the simulator's ground-truth 3D trajectory.

\- Investigated the relationship between camera perspective and the robot's actual movement.



\### What I learned

\- A single camera provides 2D pixel coordinates but doesn't directly measure depth.

\- Different 3D positions can project onto similar 2D locations.

\- Tracking an object accurately in an image doesn't guarantee accurate 3D reconstruction.



\### Biggest takeaway

One of the largest challenges in video-only reconstruction is determining how far the robot is from the camera.



\## Day 4 — Compare Reconstruction Methods



\### What I worked on

\- Implemented several reconstruction approaches using different information sources.

\- Tested a video-only reconstruction using fixed camera depth.

\- Added robot action commands to estimate 3D displacement.

\- Generated virtual IMU acceleration measurements from simulation data.

\- Combined video, actions, and IMU information.

\- Trained a calibrated action model using 6,552 samples from 99 other episodes.



\### Results



| Method | Average position error |

|---|---:|

| Video only | 10.70 cm |

| Video + basic actions | 6.00 cm |

| Video + virtual IMU | 75.64 cm |

| Video + actions + virtual IMU | 27.26 cm |

| Video + calibrated actions | 0.71 cm |

| Calibrated actions alone | 0.04 cm |



\### Problems I ran into

\- Fixed-depth reconstruction couldn't accurately represent changes in distance from the camera.

\- Virtual IMU integration produced large errors because the initial velocity wasn't accurately known.

\- Combining multiple data sources sometimes made the reconstruction worse.

\- The calibrated action model required training data and a known initial 3D position.



\### What I learned

\- Action commands don't directly equal actual robot displacement.

\- Linear regression can learn how a specific robot responds to action commands.

\- Additional information doesn't automatically improve reconstruction accuracy.

\- Sensor fusion should consider the reliability of different data sources.



\### Biggest takeaway

Our calibrated action model provided very accurate displacement predictions, but that doesn't prove the INSIGHTS video alone contains enough information to recover the same trajectory.



\## Day 5 — Define the Benchmark



\### What I worked on

Created `src/evaluation/metrics.py` and implemented seven evaluation metrics:



1\. Position MAE — meters

2\. Position RMSE — meters

3\. Velocity MAE — meters/second

4\. Velocity RMSE — meters/second

5\. Acceleration RMSE — meters/second²

6\. Orientation error — degrees

7\. Timing error — milliseconds



Created `test\_metrics.py` to verify the calculations and `evaluate\_week6.py` to evaluate our reconstruction methods.



Modified velocity and acceleration calculations to account for uneven time intervals caused by missing simulation steps.



\### Benchmark results



| Method | Position MAE | Velocity MAE | Acceleration RMSE |

|---|---:|---:|---:|

| Video only | 0.10695 m | 0.16766 m/s | 3.40565 m/s² |

| Video + actions | 0.06002 m | 0.10338 m/s | 2.88400 m/s² |

| Video + IMU | 0.75641 m | 0.56262 m/s | 3.64706 m/s² |

| Video + actions + IMU | 0.27255 m | 0.19462 m/s | 2.34173 m/s² |

| Calibrated fusion | 0.00714 m | 0.04827 m/s | 2.59157 m/s² |



All five methods were evaluated on the same 69 aligned simulation steps.



\### Additional measurements



\*\*Timing:\*\*

\- Mean relative alignment error: 26.67 ms

\- Final timeline offset: 40 ms

\- These are relative video-timing measurements, not actual capture latency.



\*\*Orientation:\*\*

\- Fixed-orientation block baseline mean error: 0.2290°

\- Maximum error: 1.4191°, at step 43

\- This baseline used the known initial block orientation; it wasn't reconstructed from video.



\### Problems I ran into

\- Missing simulation steps initially caused incorrect velocity and acceleration calculations.

\- Orientation information wasn't available in our existing reconstructed trajectories.

\- Video timestamps didn't provide independent real-world capture latency measurements.

\- Differentiating noisy position estimates amplified errors in velocity and acceleration.



\### Biggest takeaway

A reconstruction method can accurately recover one part of the physical state while performing poorly on another. Evaluating position alone isn't sufficient to determine overall reconstruction quality.



\---



\## Week 6 — Overall Reflection



\### What I accomplished

\- Developed a computer vision tracking and reconstruction pipeline.

\- Tested multiple combinations of available information.

\- Developed a calibrated action model.

\- Implemented and tested all seven benchmark metrics.

\- Evaluated position, velocity, and acceleration accuracy across five methods.

\- Established preliminary orientation and timing baselines.



\### Most important things I learned

\- Video-only reconstruction is limited by missing depth information.

\- Actions can provide useful information about robot displacement.

\- IMU-based reconstruction depends strongly on correct initialization.

\- More data doesn't always mean better reconstruction.

\- Ground truth and properly aligned timestamps are essential for accurate evaluation.

\- Different components of physical state must be evaluated separately.



\### What I can do now that I couldn't do before

I can track a robot from video, estimate its 3D trajectory using multiple information sources, compare those estimates against ground truth, and quantitatively measure position, velocity, acceleration, orientation, and timing errors using reusable evaluation functions.



\### What still needs improvement

\- Evaluate reconstruction methods across more episodes.

\- Improve estimation and fusion of uncertain information.

\- Develop actual video-based orientation reconstruction.

\- Obtain independent timing measurements to evaluate recording latency.



\*\*Final weekly takeaway:\*\* Week 6 established the first quantitative framework for answering our overall research question: how much of a robot's true physical state can be reconstructed as additional information becomes available?

