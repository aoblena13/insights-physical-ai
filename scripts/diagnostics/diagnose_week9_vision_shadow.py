
"""Week 9: Compare vision accuracy with and without vision-based control."""

from collections import deque
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

from src.sim.controller import OracleController
from scripts.evaluation.evaluate_week9_perception_control import (
    encode_frame,
    estimate_gripper,
)

gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day5")
START_SEED = 2000
EPISODES = 100
LAST_STEP = 12

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100,
)

env.unwrapped.target_in_the_air = False

records = []

print("Running shadow-mode vision evaluation...", flush=True)

try:
    for i in range(EPISODES):
        seed = START_SEED + i
        obs, _ = env.reset(seed=seed)

        controller = OracleController()
        history = deque(maxlen=4)

        for step in range(LAST_STEP + 1):

            # Estimate from the current camera image.
            frame = env.render()
            history.append(encode_frame(frame))

            if len(history) == 4:
                estimate = estimate_gripper(history)
                truth = obs["observation"][:3]

                error_cm = (
                    np.linalg.norm(estimate - truth) * 100
                )

                records.append({
                    "seed": seed,
                    "step": step,
                    "position_error_cm": error_cm,
                })

            # IMPORTANT:
            # The oracle receives PERFECT observations.
            # Vision predictions never control the robot.
            action = controller.get_action(obs)

            obs, _, terminated, truncated, _ = env.step(
                action
            )

            if terminated or truncated:
                break

        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{EPISODES} episodes", flush=True)

finally:
    env.close()

shadow = pd.DataFrame(records)

shadow.to_csv(
    OUT / "shadow_vision_errors.csv",
    index=False,
)

vision = pd.read_csv(
    OUT / "perception_details_2000_100.csv"
)

vision = vision[
    vision["step"].between(3, LAST_STEP)
].copy()

shadow["condition"] = "Perfect-state control"
vision["condition"] = "Vision-based control"

combined = pd.concat(
    [
        shadow[
            ["step", "position_error_cm", "condition"]
        ],
        vision[
            ["step", "position_error_cm", "condition"]
        ],
    ],
    ignore_index=True,
)

summary = (
    combined.groupby(["condition", "step"])
    ["position_error_cm"]
    .agg(
        episodes="count",
        rmse_cm=lambda x: np.sqrt(np.mean(x**2)),
    )
    .reset_index()
)

comparison = summary.pivot(
    index="step",
    columns="condition",
    values="rmse_cm",
)

comparison.to_csv(
    OUT / "shadow_vs_closed_loop.csv"
)

print("\nVISION RMSE COMPARISON (CM)")
print("--------------------------------")
print(comparison.round(2).to_string())

print("\nSaved:")
print(OUT / "shadow_vision_errors.csv")
print(OUT / "shadow_vs_closed_loop.csv")
