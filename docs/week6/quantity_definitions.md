\# Week 6 — Day 1: Define the Quantities



\## Goal

Define the quantities we want to reconstruct from INSIGHTS recordings and compare against simulator ground truth.



\## Reconstruction Targets



\### 1. End-Effector Position (X, Y, Z)

\- \*\*Definition:\*\* The gripper's location in 3D space.

\- \*\*Unit:\*\* Meters (m)

\- \*\*Ground truth:\*\* `observation\[0:3]`

\- \*\*Measurement:\*\* Distance between actual and reconstructed XYZ positions.



\### 2. Object Position (X, Y, Z)

\- \*\*Definition:\*\* The block's location in 3D space.

\- \*\*Unit:\*\* Meters (m)

\- \*\*Ground truth:\*\* `observation\[3:6]`

\- \*\*Measurement:\*\* Distance between actual and reconstructed XYZ positions.



\### 3. End-Effector Velocity (X, Y, Z)

\- \*\*Definition:\*\* The speed and direction of gripper movement along each axis.

\- \*\*Unit:\*\* Meters per second (m/s)

\- \*\*Measurement:\*\* Difference between actual and reconstructed velocities.



\### 4. Object Velocity (X, Y, Z)

\- \*\*Definition:\*\* The speed and direction of block movement along each axis.

\- \*\*Unit:\*\* Meters per second (m/s)

\- \*\*Measurement:\*\* Difference between actual and reconstructed velocities.



\### 5. Acceleration

\- \*\*Definition:\*\* The rate at which velocity changes over time.

\- \*\*Unit:\*\* Meters per second squared (m/s²)

\- \*\*Measurement:\*\* Difference between actual and reconstructed accelerations.



\### 6. Object Orientation

\- \*\*Definition:\*\* The block's rotation in 3D space.

\- \*\*Unit:\*\* Radians or quaternion representation.

\- \*\*Measurement:\*\* Angular difference between actual and reconstructed orientation.



\### 7. Event Timing

\- \*\*Definition:\*\* When important actions occur, such as grasping, lifting, transporting, and releasing the block.

\- \*\*Unit:\*\* Seconds (s)

\- \*\*Measurement:\*\* Time difference between actual and reconstructed events.



\## Evaluation Approach



For each quantity, compare:



1\. \*\*Ground truth:\*\* Actual values recorded directly from the simulator.

2\. \*\*Reconstructed values:\*\* Values estimated from INSIGHTS recordings.

3\. \*\*Error:\*\* Difference between the reconstructed and ground-truth values.



\## Initial Focus



Start with \*\*end-effector position (X, Y, Z)\*\*.



Do not attempt all quantities simultaneously.



\## Day 1 Outcome



Defined all seven reconstruction targets, their units, and how their accuracy will eventually be evaluated.



\*\*Next:\*\* Begin end-effector position reconstruction.

