
"""Week 9 Day 3: Evaluate the privileged oracle teacher."""

from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day3_table_goals")
TRAJECTORIES = OUT / "successful_trajectories"

TRAJECTORIES.mkdir(parents=True, exist_ok=True)

NUM_EPISODES = 100
START_SEED = 2000
MAX_STEPS = 100

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=MAX_STEPS
)

# Match the original Week 5 reliability conditions.
env.unwrapped.target_in_the_air = False

results = []

print("\nWEEK 9 DAY 3 — TEACHER EVALUATION")
print("----------------------------------------")
print("Controller: OracleController")
print("Evaluation episodes:", NUM_EPISODES)
print("Seeds:", START_SEED, "-", START_SEED + NUM_EPISODES - 1)

try:
    for episode in range(NUM_EPISODES):

        seed = START_SEED + episode

        obs, info = env.reset(seed=seed)
        controller = OracleController()

        # Save initial observation.
        observations = [
            obs["observation"].copy()
        ]
        achieved_goals = [
            obs["achieved_goal"].copy()
        ]
        desired_goals = [
            obs["desired_goal"].copy()
        ]

        actions = []
        rewards = []
        phases = []

        success = False
        steps_taken = 0

        # ---------------------------------------
        # OBSERVATION -> POLICY -> ACTION
        # ---------------------------------------

        for step in range(1, MAX_STEPS + 1):

            action = np.asarray(
                controller.get_action(obs),
                dtype=np.float32
            )

            assert action.shape == (4,)
            assert np.isfinite(action).all()

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps_taken = step

            # Record action and resulting state.
            actions.append(action.copy())
            rewards.append(float(reward))
            phases.append(str(controller.phase))

            observations.append(
                obs["observation"].copy()
            )
            achieved_goals.append(
                obs["achieved_goal"].copy()
            )
            desired_goals.append(
                obs["desired_goal"].copy()
            )

            # Success requires the oracle to
            # complete its release phase.
            if controller.phase == "done":

                success = bool(
                    info.get("is_success", False)
                )
                break

            if (
                controller.failed
                or terminated
                or truncated
            ):
                break

        # ---------------------------------------
        # FINAL ERROR
        # ---------------------------------------

        final_error = float(
            np.linalg.norm(
                obs["achieved_goal"]
                - obs["desired_goal"]
            )
        )

        # ---------------------------------------
        # SAVE SUCCESSFUL TRAJECTORY
        # ---------------------------------------

        if success:

            trajectory_path = (
                TRAJECTORIES
                / f"episode_{episode + 1:03d}.npz"
            )

            np.savez_compressed(
                trajectory_path,
                seed=seed,
                actions=np.stack(actions),
                observations=np.stack(observations),
                achieved_goals=np.stack(achieved_goals),
                desired_goals=np.stack(desired_goals),
                rewards=np.asarray(
                    rewards,
                    dtype=np.float32
                ),
                phases=np.asarray(phases),
                success=True,
                final_goal_error_m=final_error
            )

        # ---------------------------------------
        # RECORD EPISODE METRICS
        # ---------------------------------------

        results.append({
            "episode": episode + 1,
            "seed": seed,
            "success": success,
            "steps_taken": steps_taken,
            "steps_to_success": (
                steps_taken if success else np.nan
            ),
            "final_goal_error_m": final_error,
            "final_phase": str(controller.phase),
            "failure_reason": (
                str(controller.failure_reason)
                if controller.failed else ""
            )
        })

        print(
            f"Episode {episode + 1:03d} | "
            f"Success: {success} | "
            f"Steps: {steps_taken:3d} | "
            f"Error: {final_error:.4f} m",
            flush=True
        )

finally:
    env.close()


# ===============================================
# SUMMARY
# ===============================================

df = pd.DataFrame(results)

output_csv = OUT / "teacher_evaluation_100.csv"
df.to_csv(output_csv, index=False)

successful = df[df["success"]]

success_rate = (
    df["success"].mean() * 100
)

mean_steps = (
    float(successful["steps_to_success"].mean())
    if len(successful) else float("nan")
)

print("\nWEEK 9 DAY 3 — FINAL RESULTS")
print("----------------------------------------")
print("Total episodes:", len(df))
print("Successful episodes:", len(successful))
print(f"Success rate: {success_rate:.1f}%")
print(f"Mean steps to success: {mean_steps:.2f}")
print(
    "Mean final goal error:",
    f"{df['final_goal_error_m'].mean():.4f} m"
)
print(
    "Mean successful goal error:",
    (
        f"{successful['final_goal_error_m'].mean():.4f} m"
        if len(successful) else "N/A"
    )
)
print("Trajectories saved:", len(successful))
print("Evaluation CSV:", output_csv)
print("Trajectory folder:", TRAJECTORIES)

print("\nDAY 3 EVALUATION COMPLETE")
