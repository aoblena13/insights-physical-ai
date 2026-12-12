
"""Experiment 10: recover benchmark ground truth."""

from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

gym.register_envs(gymnasium_robotics)

ACTIONS = Path("results/benchmark_actions.npy")
REFERENCES = Path("results/reference_frames")
OUTPUT = Path("results/week8/insights_vs_pristine")

OUTPUT.mkdir(parents=True, exist_ok=True)

actions = np.load(ACTIONS)

assert len(actions) == 100

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

records = []
image_errors = []

try:
    observation, _ = env.reset(seed=42)

    for step, action in enumerate(actions, start=1):

        observation, _, _, _, _ = env.step(action)

        replay = env.render()

        reference_path = (
            REFERENCES / f"frame_{step:03d}.png"
        )

        reference = cv2.imread(str(reference_path))

        if reference is None:
            raise RuntimeError(
                f"Missing reference frame: {step}"
            )

        reference = cv2.cvtColor(
            reference,
            cv2.COLOR_BGR2RGB
        )

        if reference.shape != replay.shape:
            raise RuntimeError(
                f"Resolution mismatch at step {step}"
            )

        exact = np.array_equal(
            replay,
            reference
        )

        mae = np.abs(
            replay.astype(np.float32)
            - reference.astype(np.float32)
        ).mean()

        image_errors.append(mae)

        if not exact:
            raise RuntimeError(
                f"Replay mismatch at step {step}: "
                f"MAE={mae:.6f}"
            )

        xyz = observation["observation"][:3]

        records.append({
            "step": step,
            "sim_time_s": step * 0.04,
            "x": float(xyz[0]),
            "y": float(xyz[1]),
            "z": float(xyz[2]),
        })

finally:
    env.close()

ground_truth = pd.DataFrame(records)

destination = OUTPUT / "benchmark_ground_truth.csv"

ground_truth.to_csv(
    destination,
    index=False
)

print("\nBENCHMARK GROUND TRUTH")
print("--------------------------------")
print("Steps checked:", len(image_errors))
print("Exact image matches:", len(image_errors))
print("Maximum image MAE:", max(image_errors))
print("Ground-truth rows:", len(ground_truth))
print("Saved:", destination)
print("Pristine replay validation: PASSED")
