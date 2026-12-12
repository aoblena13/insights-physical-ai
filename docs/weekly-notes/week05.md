# Week 5 — Oracle Controller & Dataset Generation

**Project:** INSIGHTS Physical AI Capture Benchmark  
**Status:** Completed  
**Simulator:** Gymnasium Robotics — FetchPickAndPlace-v4

## Day 1 — Define the Standard Episode

**Goal:** Establish a consistent robot task for benchmarking.

**What I did:**
- Defined a pick-and-place task with seven phases: approach, descend, grasp, lift, transport, lower, and release.
- Established success as placing and releasing the block at the target.
- Decided to vary random seeds for different starting conditions.
- Established a maximum of 100 steps per episode.

**What I learned:**
- Standardized tasks make experiments comparable.
- Random seeds help reproduce starting conditions.
- Different starting conditions help evaluate controller reliability.

## Day 2 — Build the Oracle Controller

**Goal:** Create a controller that automatically completes the pick-and-place task.

**What I did:**
- Created `src/sim/controller.py`.
- Implemented closed-loop control using gripper, block, and target positions.
- Used proportional control to calculate movement commands.
- Tested the controller using `scripts/validation/test_oracle_controller.py`.

**Results:**
- Seed 42 completed successfully in 69 steps.
- Final goal error: approximately 0.0022 m.

**What I learned:**
- Closed-loop control continuously adjusts movement based on new observations.
- Position error determines the direction and magnitude of movement.
- A controller can use different phases to complete a complex task.

## Day 3 — Test Controller Reliability

**Goal:** Evaluate the controller across 20 different episodes.

**What I did:**
- Created `scripts/validation/test_oracle_reliability.py`.
- Tested seeds 1000–1019.
- Initially achieved 13/20 successful episodes (65%).
- Created `scripts/diagnostics/diagnose_oracle.py` to investigate failures.
- Discovered the simulator sometimes generated elevated targets.
- Disabled elevated targets using `env.unwrapped.target_in_the_air = False`.
- Reran all 20 episodes.

**Final results:**
- Successful episodes: 20/20
- Success rate: 100%
- Average steps: 65.2
- Average goal error: 0.0020 m

**What I learned:**
- Failures can result from incorrect experimental assumptions rather than controller problems.
- The simulator's goal configuration must match the intended task.
- Diagnosing individual failed episodes helps identify root causes.

## Day 4 — Exact Replay

**Goal:** Reproduce the same robot trajectory using saved action commands.

**What I did:**
- Created `scripts/validation/test_exact_replay.py`.
- Ran the oracle controller using seed 1001.
- Recorded 70 action commands and 71 position states.
- Reset the simulator to the same initial conditions.
- Replayed the recorded actions without using the oracle controller.
- Compared original and replayed gripper and block positions.

**Results:**
- Original success: True
- Replay success: True
- Maximum gripper position error: 0.0000000000 m
- Maximum block position error: 0.0000000000 m
- Result: PASS

**What I learned:**
- Saving actions allows previously executed commands to be replayed.
- Saving initial conditions is essential for reproducibility.
- Exact replay enables fair comparisons between recording configurations.
- Comparing trajectories at every step is more informative than comparing only final outcomes.

## Day 5 — Generate and Validate the Dataset

**Goal:** Generate 100 successful robot episodes and save their simulation data.

**What I did:**
- Created `scripts/dataset/generate_week5_dataset.py`.
- Generated 100 episodes using seeds 1000–1099.
- Saved actions, observations, goals, rewards, and success information.
- Created `scripts/validation/validate_week5_dataset.py`.
- Validated the structure, dimensions, finite values, and success flags of all 100 episode files.

**Results:**
- Episodes generated: 100
- Successful episodes: 100
- Success rate: 100%
- Average steps: 66.2
- Average goal error: 0.0020 m
- Dataset validation: PASS

**Output:** `results/week5/dataset/`

## Challenges and Solutions

**Challenge 1:** The controller initially achieved only 65% success.

**Solution:** Diagnosed a failed episode and discovered that elevated targets conflicted with our requirement to release the block. Restricted target generation to the table.

**Challenge 2:** Needed to confirm that replayed actions produced identical robot movements.

**Solution:** Recorded gripper and block positions during both runs and compared their trajectories numerically.

## Biggest Takeaways

1. Closed-loop control adapts to changing positions, while action replay follows saved commands.
2. Simulator configuration must match the experiment's definition of success.
3. Random seeds and recorded actions are important for reproducibility.
4. Ground-truth positions allow us to verify trajectories instead of relying only on visual inspection.
5. Dataset validation is necessary before using recorded data in future experiments.

## Week 5 Summary

Successfully built a scripted oracle controller, diagnosed and resolved a task-configuration issue, verified exact trajectory replay, and generated a validated dataset of 100 successful pick-and-place episodes.

**Next step:** Use these trajectories as ground truth for evaluating INSIGHTS recording quality and accuracy.