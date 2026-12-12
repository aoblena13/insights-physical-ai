
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
from pathlib import Path

from src.sim.controller import OracleController

# -------------------------
# Configuration
# -------------------------

gym.register_envs(gymnasium_robotics)

SEED = 1001
MAX_STEPS = 100

OUTPUT = Path("results/week5")
OUTPUT.mkdir(parents=True, exist_ok=True)

# -------------------------
# Create simulator
# -------------------------

env = gym.make(
    "FetchPickAndPlace-v4",
    max_episode_steps=MAX_STEPS
)

obs, info = env.reset(seed=SEED)
controller = OracleController()

initial_block_z = float(obs["achieved_goal"][2])
previous_phase = controller.phase

records = []

print(f"\nDIAGNOSING SEED {SEED}")
print("--------------------------------")

# -------------------------
# Run episode
# -------------------------

try:
    for step in range(1, MAX_STEPS + 1):

        # Read state before action
        state = obs["observation"]

        gripper_before = state[0:3].copy()
        block_before = state[3:6].copy()

        phase_before = controller.phase

        # Calculate controller action
        action = controller.get_action(obs)

        # Execute action
        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        # Read updated positions
        state = obs["observation"]

        gripper = state[0:3].copy()
        block = state[3:6].copy()
        goal = obs["desired_goal"].copy()

        # Calculate measurements
        distance = float(
            np.linalg.norm(gripper - block)
        )

        goal_error = float(
            np.linalg.norm(block - goal)
        )

        block_lift = float(
            block[2] - initial_block_z
        )

        vertical_error = float(
            block[2] - goal[2]
        )

        # Save step data
        records.append({
            "step": step,
            "phase": phase_before,
            "next_phase": controller.phase,

            "gripper_x": float(gripper[0]),
            "gripper_y": float(gripper[1]),
            "gripper_z": float(gripper[2]),

            "block_x": float(block[0]),
            "block_y": float(block[1]),
            "block_z": float(block[2]),

            "target_x": float(goal[0]),
            "target_y": float(goal[1]),
            "target_z": float(goal[2]),

            "block_lift_m": block_lift,
            "vertical_error_m": vertical_error,

            "gripper_block_distance_m": distance,
            "goal_error_m": goal_error,

            "action_x": float(action[0]),
            "action_y": float(action[1]),
            "action_z": float(action[2]),
            "action_gripper": float(action[3])
        })

        # -------------------------
        # Detect phase transitions
        # -------------------------

        if controller.phase != previous_phase:

            print(
                f"\nStep {step:02d}: "
                f"{previous_phase} -> {controller.phase}"
            )

            print(
                f"  Block lift: {block_lift:.3f} m"
            )

            print(
                f"  Gripper-block distance: "
                f"{distance:.3f} m"
            )

            print(
                f"  Goal error: {goal_error:.3f} m"
            )

            # Additional release diagnostics
            if controller.phase == "release":

                print("\n  RELEASE HEIGHT ANALYSIS")
                print("  -----------------------")

                print(
                    f"  Block Z: {block[2]:.4f} m"
                )

                print(
                    f"  Target Z: {goal[2]:.4f} m"
                )

                print(
                    f"  Vertical error: "
                    f"{vertical_error:.4f} m"
                )

                print(
                    f"  Initial block Z: "
                    f"{initial_block_z:.4f} m"
                )

            previous_phase = controller.phase

        # Stop after episode completes
        if controller.phase == "done":
            break

        if controller.failed or terminated or truncated:
            break

finally:
    env.close()

# -------------------------
# Save diagnostic data
# -------------------------

df = pd.DataFrame(records)

csv_path = OUTPUT / "diagnosis_seed1001.csv"

df.to_csv(csv_path, index=False)

# -------------------------
# Final summary
# -------------------------

print("\nFINAL RESULTS")
print("--------------------------------")

print("Final phase:", controller.phase)

print(
    f"Final goal error: "
    f"{df['goal_error_m'].iloc[-1]:.4f} m"
)

print(
    f"Maximum block lift: "
    f"{df['block_lift_m'].max():.4f} m"
)

print(
    f"Maximum gripper-block distance: "
    f"{df['gripper_block_distance_m'].max():.4f} m"
)

print("\nSaved:", csv_path)
