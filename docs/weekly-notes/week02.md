\# Week 2 Notes



\## Day 1



\### What I Did

\- Created 'src/capture/episode\_recorder.py'

\-Connected episode recorder to run\_scripted\_robot.py

\-Recorded data for every simulation step and saved it to data/raw



\### What I Learned

\- Formatting the data collection by using a class a list

\-CSV is useful for storing table-like data

\-JSON is useful for storing metadata/settings about an experiment

\-Data recording pipeline:



simulation step

→ get action and observation

→ record ground-truth data

→ temporarily store rows

→ save rows to CSV

→ save experiment information to JSON



\### Problems / Errors

\- Running `python scripts\\simulation\\run\_scripted\_robot.py` caused:

&#x20; `ModuleNotFoundError: No module named 'src'`

\- Fixed it by running the script as a module:

&#x20; `python -m scripts.simulation.run\_scripted\_robot`

\- Got a `TabError` from mixing tabs and spaces in `episode\_recorder.py`.

\- Fixed it in VS Code using "Convert Indentation to Spaces".

\- The old trajectory data numbered steps 0-49 while the new recorder used 1-50.

\- Changed the trajectory step numbering to 1-50 so both datasets are consistent.



\### Questions / Things I Still Don't Understand

\- 





\## Day 2



\### What I Did

\- Created `src/reconstruction/finite\_difference.py`.

\- Implemented finite-difference velocity using:

&#x20; v ≈ Δx / Δt

\- Used the 25 Hz control rate, giving a timestep of:

&#x20; dt = 0.04 s

\- Loaded the gripper X, Y, and Z positions from `ground\_truth.csv`.

\- Calculated velocity from consecutive position samples.

\- Added the simulator's gripper velocity (`obs\[20:23]`) to the ground-truth recorder so I could compare both methods from the same experiment.

\- Created `scripts/evaluation/analyze\_velocity.py` to compare the calculated velocity with the simulator velocity.

\- Plotted finite-difference X velocity against simulator X velocity.

\- Ran an additional test using positions before and after individual `env.step()` calls to verify that the difference was not simply caused by comparing the wrong timesteps.



\### What I Learned

\- 



\### Results / Observations

\- The finite-difference velocity and simulator velocity were not numerically identical.

\- Example:

&#x20; - Finite difference: \~0.406 m/s

&#x20; - Simulator: \~0.280 m/s

\- Even though the magnitudes differed, both velocity curves followed a very similar trend.

\- Both showed the gripper moving in the positive X direction and gradually slowing toward zero.



\### Problems / Errors

\- The finite-difference array had 49 values while the original trajectory had 50 positions. This happens because calculating a difference requires two position samples.

\- I aligned the comparison by removing the first simulator/time sample.

\- The Matplotlib graph did not appear as a pop-up window, so I saved it as `results/velocity\_comparison.png`.

\- Initially I was unsure why the calculated and simulator velocities differed, so I tested individual `env.step()` intervals and confirmed that the discrepancy was still present.



\### Why They Differ

Finite difference estimates velocity from the change in sampled positions over a 0.04-second interval:

v ≈ (x\_after - x\_before) / 0.04

This represents motion across the sampling interval. The simulator velocity comes from the simulator's internal state. Because the two velocities are obtained differently, they do not have to be numerically identical.

The important result is that the finite-difference reconstruction captured the same overall motion trend as the simulator.



\### Questions / Things I Still Don't Understand

\- 





\## Day 3 — Calculate Acceleration



\### Goal

Calculate gripper acceleration from the reconstructed velocity data and understand how differentiation affects noise and small variations.



\### What I Did

\- Used the finite-difference function from Day 2 again.

\- Calculated X, Y, and Z acceleration from the reconstructed velocity:

&#x20; a ≈ Δv / Δt

\- Used the same timestep of:

&#x20; dt = 0.04 s

\- Created a separate time array for acceleration because 50 position samples produce 49 velocity samples and 48 acceleration samples.

\- Plotted the gripper's X position, X velocity, and X acceleration.

\- Saved the new position and acceleration plots in the `results` folder.



\### Results

\- The gripper's X position increased and gradually leveled off.

\- The X velocity remained positive but decreased toward zero, showing that the gripper was still moving in the positive X direction but slowing down.

\- The X acceleration was mostly negative, which agrees with the decreasing positive velocity.

\- The acceleration graph had much larger and sharper variations than the position and velocity graphs.



\### Why Acceleration Has More Variation

Velocity is calculated using:

v ≈ Δx / Δt

Acceleration is calculated by differentiating again:

a ≈ Δv / Δt

Since dt = 0.04 s, dividing by 0.04 amplifies small differences between samples. Small variations in position become more noticeable in velocity, and those variations can be amplified even further when velocity is differentiated to calculate acceleration.



\### Problems / Troubleshooting

\- Acceleration had 48 samples while velocity had 49 and position had 50.

\- I created a separate acceleration time array using the remaining 48 timestamps so the graph dimensions matched.

\- Initially only the velocity graph appeared because `plt.show()` was called before the other graphs were created.

\- I moved `plt.show()` to the bottom of the script so all three graphs could be generated.



\### Biggest Takeaways

\- Acceleration can be reconstructed from velocity using finite differences.

\- Positive velocity with negative acceleration means the robot is moving in the positive direction while slowing down.

\- Each finite-difference operation reduces the number of samples by one.

\- Differentiation amplifies small variations and measurement noise.

\- Acceleration estimates can therefore appear much noisier than position measurements.

\- This becomes especially important with real robot sensor data, where measurements are not perfectly clean.



\## Day 4 — Filtering



\### Goal

Test whether filtering makes reconstructed velocity and acceleration more accurate.



\### What I Did

\- Created `filtering.py`.

\- Implemented moving average and Savitzky-Golay filters.

\- Filtered reconstructed velocity and acceleration.

\- Compared raw, filtered, and simulator reference data.

\- Used MAE to measure accuracy.



\### Results

\- Filtering had little effect on velocity.

\- Acceleration MAE:

&#x20; - Raw: 0.06444 m/s²

&#x20; - Moving Average: 0.06465 m/s²

&#x20; - Savitzky-Golay: 0.06417 m/s²

\- Savitzky-Golay slightly improved acceleration accuracy.



\### Troubleshooting

\- Fixed sample-length mismatches caused by moving-average filtering.

\- Fixed `NameError` issues caused by variables being used before they were defined.



\### Key Takeaways

\- Smoother does not always mean more accurate.

\- Differentiation amplifies small variations/noise.

\- MAE lets us measure accuracy against a reference.

\- Comparisons need to use the same timestamps.



\## Day 5 — Reproducibility



\### What I Did

\- Tested seeds 42, 43, 44, and 45.

\- Ran seed 42 three separate times.

\- Compared initial block and goal positions.

\- Applied the same deterministic action `\[0.5, 0, 0, 0]` for 50 steps.

\- Compared the final gripper position across runs.

\- Created the Week 2 deliverables:

&#x20; - `02\_ground\_truth.ipynb`

&#x20; - `03\_dynamics.ipynb`



\### Results

\- Seed 42 produced the same initial conditions every time.

\- Different seeds produced different block and goal positions.

\- The fixed +X action produced the same final gripper position for all tested seeds.

\- Repeating seed 42 with the same actions reproduced the same result.



\### Key Takeaways

\- A seed makes randomized experiments repeatable.

\- Same seed + same actions can reproduce the same experiment.

\- Different seeds change randomized starting conditions.

\- Different starting conditions do not necessarily change every result.

\- Reproducibility makes experiments easier to compare and debug.



\### Troubleshooting / Challenges

\- Initially, I only compared the block and goal positions across different seeds.

\- I went back and also tested the deterministic scripted action to fully complete the reproducibility test.





\## Files Created

\- `src/capture/episode\_recorder.py`

\- `src/reconstruction/finite\_difference.py`

\- `src/reconstruction/filtering.py`

\- `scripts/validation/test\_reproducibility.py`

\- `data/raw/EXP-001/ground\_truth.csv`

\- `data/raw/EXP-001/metadata.json`

\- `notebooks/02\_ground\_truth.ipynb`

\- `notebooks/03\_dynamics.ipynb`



\## Things I Can Do Now

\- Record ground-truth data from a robot simulation.

\- Save experiment data to CSV and metadata to JSON.

\- Calculate velocity from position using finite differences.

\- Calculate acceleration from velocity.

\- Compare reconstructed data against simulator reference data.

\- Apply moving-average and Savitzky-Golay filters.

\- Use MAE to compare reconstruction accuracy.

\- Test whether a simulation experiment is reproducible using seeds.

\- Use Jupyter notebooks to analyze and visualize experiment data.



\## Biggest Takeaways

\- Ground truth acts as the "answer key" for evaluating reconstructed physical state.

\- Velocity can be estimated from changes in position over time.

\- Acceleration can be estimated from changes in velocity over time.

\- Differentiation amplifies small variations and noise.

\- Smoother data does not automatically mean more accurate data.

\- Accuracy should be measured against a reference instead of judged visually.

\- Using the same seed and actions makes an experiment reproducible.

\- Different seeds can change randomized starting conditions without necessarily changing every result.



\## Problems I Ran Into

\- Had indentation/`TabError` issues in `episode\_recorder.py`.

\- Needed to run scripts with `python -m` so Python could find the `src` package.

\- Simulator velocity did not exactly match finite-difference velocity.

\- Had to correctly align timestamps and array lengths before calculating MAE.

\- Moving-average filtering shortened the data arrays.

\- Had some `NameError` issues from using variables before defining them.

\- Initially tested different seeds without fully comparing the deterministic scripted action.



\## Questions Going Into Next Week

\- How do we simulate a physical sensor like an IMU?

\- How will different sensor sampling rates affect reconstructed motion?

\- How much will noise affect velocity and acceleration estimates?

\- How accurately can physical state be reconstructed when we no longer have perfect simulator data?

