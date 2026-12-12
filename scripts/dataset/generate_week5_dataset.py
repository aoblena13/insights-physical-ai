
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

# Configuration
NUM_EPISODES = 100
START_SEED = 1000
MAX_STEPS = 100

OUTPUT = Path("results/week5/dataset")
OUTPUT.mkdir(parents=True, exist_ok=True)

summaries = []

print("\nWEEK 5 - GENERATING 100 EPISODES")
print("--------------------------------")

for episode_num in range(NUM_EPISODES):

    seed = START_SEED + episode_num

    # Create simulator
    env = gym.make(
        "FetchPickAndPlace-v4",
        max_episode_steps=MAX_STEPS
    )

    # Only generate goals on the table
    env.unwrapped.target_in_the_air = False

    obs, info = env.reset(seed=seed)

    # New controller for each episode
    controller = OracleController()

    # Save initial observation first
    observations = [obs["observation"].copy()]
    achieved_goals = [obs["achieved_goal"].copy()]
    desired_goals = [obs["desired_goal"].copy()]

    actions = []
    rewards = []
    success_flags = []

    try:
        for step in range(MAX_STEPS):

            # Calculate the next action
            action = controller.get_action(obs)

            # Save the command
            actions.append(action.copy())

            # Execute command
            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Save resulting state
            observations.append(
                obs["observation"].copy()
            )

            achieved_goals.append(
                obs["achieved_goal"].copy()
            )

            desired_goals.append(
                obs["desired_goal"].copy()
            )

            rewards.append(float(reward))
            success_flags.append(
                bool(info["is_success"])
            )

            # Stop after release or failure
            if controller.phase == "done":
                break

            if controller.failed or terminated or truncated:
                break

        steps = len(actions)

        # Success must be reached after the release phase
        success = (
            controller.phase == "done"
            and bool(info["is_success"])
        )

        final_error = float(
            np.linalg.norm(
                obs["achieved_goal"]
                - obs["desired_goal"]
            )
        )

        # Save everything needed for later analysis
        filename = f"episode_{episode_num + 1:03d}.npz"

        np.savez_compressed(
            OUTPUT / filename,
            seed=seed,
            actions=np.array(actions),
            observations=np.array(observations),
            achieved_goals=np.array(achieved_goals),
            desired_goals=np.array(desired_goals),
            rewards=np.array(rewards),
            success_flags=np.array(success_flags),
            success=success,
            final_phase=controller.phase,
            final_error=final_error
        )

        summaries.append({
            "episode": episode_num + 1,
            "seed": seed,
            "success": success,
            "steps": steps,
            "final_phase": controller.phase,
            "final_error_m": final_error,
            "file": filename
        })

        status = "SUCCESS" if success else "FAILURE"

        print(
            f"Episode {episode_num + 1:03d} | "
            f"Seed {seed} | "
            f"{status} | "
            f"Steps {steps} | "
            f"Error {final_error:.4f} m"
        )

    finally:
        env.close()


# Save dataset summary
summary_path = OUTPUT / "dataset_summary.csv"

with open(summary_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=summaries[0].keys()
    )

    writer.writeheader()
    writer.writerows(summaries)


# Calculate statistics
successful = sum(
    row["success"] for row in summaries
)

success_rate = 100 * successful / NUM_EPISODES

avg_steps = np.mean([
    row["steps"] for row in summaries
])

avg_error = np.mean([
    row["final_error_m"] for row in summaries
])

print("\nDATASET RESULTS")
print("--------------------------------")
print("Episodes:", NUM_EPISODES)
print("Successful:", successful)
print("Failed:", NUM_EPISODES - successful)
print(f"Success rate: {success_rate:.1f}%")
print(f"Average steps: {avg_steps:.1f}")
print(f"Average goal error: {avg_error:.4f} m")
print("Dataset folder:", OUTPUT)
print("Summary:", summary_path)
