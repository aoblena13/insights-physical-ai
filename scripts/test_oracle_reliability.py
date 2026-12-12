
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
from pathlib import Path

from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

EPISODES = 20
MAX_STEPS = 100
START_SEED = 1000

OUTPUT = Path("results/week5")
OUTPUT.mkdir(parents=True, exist_ok=True)

env = gym.make(
    "FetchPickAndPlace-v4",
    max_episode_steps=MAX_STEPS
)

# Keep all placement targets on the table
env.unwrapped.target_in_the_air = False

results = []

print("\nWEEK 5 - ORACLE RELIABILITY TEST")
print("--------------------------------")

try:
    for episode in range(EPISODES):
        seed = START_SEED + episode

        obs, info = env.reset(seed=seed)
        controller = OracleController()

        success = False
        failure_reason = None
        steps_taken = 0

        for step in range(1, MAX_STEPS + 1):
            action = controller.get_action(obs)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps_taken = step

            # Check for completed episode and release
            if controller.phase == "done":
                success = bool(info.get("is_success", False))

                if not success:
                    failure_reason = "Goal not reached"

                break

            if controller.failed:
                failure_reason = (
                    controller.failure_reason or "Controller failed"
                )
                break

            if terminated or truncated:
                break

        final_error = float(
            np.linalg.norm(
                obs["achieved_goal"] - obs["desired_goal"]
            )
        )

        if not success and failure_reason is None:
            failure_reason = "Episode timeout"

        results.append({
            "episode": episode + 1,
            "seed": seed,
            "success": success,
            "steps": steps_taken,
            "final_goal_error_m": final_error,
            "final_phase": controller.phase,
            "failure_reason": failure_reason or ""
        })

        status = "SUCCESS" if success else "FAILURE"

        print(
            f"Episode {episode + 1:02d} "
            f"| Seed {seed} "
            f"| {status} "
            f"| Steps {steps_taken} "
            f"| Error {final_error:.4f} m"
        )

finally:
    env.close()

# Save results
df = pd.DataFrame(results)

csv_path = OUTPUT / "oracle_reliability.csv"
df.to_csv(csv_path, index=False)

# Summary
successes = int(df["success"].sum())
total = len(df)
success_rate = 100 * successes / total

print("\nRELIABILITY RESULTS")
print("--------------------------------")
print("Episodes:", total)
print("Successful:", successes)
print("Failed:", total - successes)
print(f"Success rate: {success_rate:.1f}%")
print(f"Average steps: {df['steps'].mean():.1f}")
print(f"Average goal error: {df['final_goal_error_m'].mean():.4f} m")
print("\nSaved:", csv_path)
