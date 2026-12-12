
"""Week 9 Day 5: Test controller sensitivity to gripper XYZ error."""

from pathlib import Path
import argparse

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day5")
OUT.mkdir(parents=True, exist_ok=True)

ERROR_LEVELS_MM = [0, 5, 10, 20, 50]
MAX_STEPS = 100


def run_episode(env, seed, error_mm):

    obs, _ = env.reset(seed=seed)
    controller = OracleController()

    # Identical noise directions for the same
    # seed across all error magnitudes.
    rng = np.random.default_rng(seed + 50000)

    success = False
    steps_taken = 0
    injected_errors = []

    for step in range(MAX_STEPS):

        # Match the rendering schedule of
        # our earlier Day 5 experiment.
        env.render()

        controller_obs = obs

        # First three steps use perfect state,
        # matching our vision experiment.
        if step >= 3 and error_mm > 0:

            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)

            error_m = error_mm / 1000.0
            perturbation = direction * error_m

            state = obs["observation"].copy()

            # Replace ONLY gripper XYZ.
            state[:3] += perturbation

            controller_obs = dict(obs)
            controller_obs["observation"] = state

            injected_errors.append(
                np.linalg.norm(perturbation)
            )

        action = controller.get_action(controller_obs)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        steps_taken = step + 1

        if controller.phase == "done":
            success = bool(info.get("is_success", False))
            break

        if controller.failed or terminated or truncated:
            break

    final_error = float(
        np.linalg.norm(
            obs["achieved_goal"] - obs["desired_goal"]
        )
    )

    return {
        "seed": seed,
        "injected_error_mm": error_mm,
        "success": success,
        "steps": steps_taken,
        "steps_to_success": (
            steps_taken if success else np.nan
        ),
        "final_goal_error_m": final_error,
        "final_phase": str(controller.phase),
        "failure_reason": (
            str(controller.failure_reason)
            if controller.failed else ""
        ),
        "mean_injected_error_mm": (
            float(np.mean(injected_errors)) * 1000
            if injected_errors else 0.0
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--start-seed",
        type=int,
        default=2000
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("Episodes must be positive")

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS
    )

    env.unwrapped.target_in_the_air = False

    results = []

    print("\nWEEK 9 — POSITION ERROR SENSITIVITY")
    print("-----------------------------------")
    print("Episodes per condition:", args.episodes)
    print("Seeds:", args.start_seed, "to",
          args.start_seed + args.episodes - 1)
    print("Error levels (mm):", ERROR_LEVELS_MM)
    print("First three control steps: perfect state")

    try:

        for error_mm in ERROR_LEVELS_MM:

            print(
                f"\nTESTING {error_mm} mm ERROR",
                flush=True
            )

            for i in range(args.episodes):

                seed = args.start_seed + i

                result = run_episode(
                    env,
                    seed,
                    error_mm
                )

                results.append(result)

                if (i + 1) % 10 == 0:
                    print(
                        f"{i + 1}/{args.episodes} episodes",
                        flush=True
                    )

            # Save progress after each condition.
            pd.DataFrame(results).to_csv(
                OUT / "position_error_sensitivity.csv",
                index=False
            )

    finally:
        env.close()

    df = pd.DataFrame(results)

    summary = (
        df.groupby("injected_error_mm")
        .agg(
            episodes=("success", "size"),
            success_rate=("success", "mean"),
            mean_steps_to_success=(
                "steps_to_success", "mean"
            ),
            mean_final_error_m=(
                "final_goal_error_m", "mean"
            )
        )
        .reset_index()
    )

    summary["success_rate_pct"] = (
        summary["success_rate"] * 100
    )

    summary = summary[
        [
            "injected_error_mm",
            "episodes",
            "success_rate_pct",
            "mean_steps_to_success",
            "mean_final_error_m"
        ]
    ]

    summary_path = OUT / "position_error_summary.csv"

    summary.to_csv(summary_path, index=False)

    print("\nPOSITION ERROR VS CONTROL SUCCESS")
    print("-----------------------------------")
    print(
        summary.round(4).to_string(index=False)
    )

    print("\nFAILED EPISODES BY FINAL PHASE")
    failed = df[~df["success"]]

    if len(failed):
        print(
            pd.crosstab(
                failed["injected_error_mm"],
                failed["final_phase"]
            ).to_string()
        )
    else:
        print("No failures")

    print("\nSaved:", summary_path)
    print("Saved:", OUT / "position_error_sensitivity.csv")
    print("EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
