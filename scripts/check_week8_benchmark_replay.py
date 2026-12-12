
"""Check whether benchmark replay matches pristine images."""

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import cv2

gym.register_envs(gymnasium_robotics)

actions = np.load("results/benchmark_actions.npy")

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

observation, _ = env.reset(seed=42)

check_steps = [1, 28, 53, 75, 100]

print("\nPRISTINE REPLAY VALIDATION")
print("--------------------------------")

for step, action in enumerate(actions, start=1):

    observation, _, _, _, _ = env.step(action)

    # Render every step, matching the original recorder.
    replay = env.render()

    if step not in check_steps:
        continue

    path = (
        f"results/reference_frames/frame_{step:03d}.png"
    )

    reference = cv2.imread(path)

    if reference is None:
        raise RuntimeError(f"Missing image: {path}")

    reference = cv2.cvtColor(
        reference,
        cv2.COLOR_BGR2RGB
    )

    if replay.shape != reference.shape:
        raise RuntimeError(
            f"Shape mismatch at step {step}: "
            f"{replay.shape} vs {reference.shape}"
        )

    difference = np.abs(
        replay.astype(np.float32)
        - reference.astype(np.float32)
    )

    mae = difference.mean()

    print(
        f"Step {step:3d} | "
        f"Image MAE: {mae:.4f} | "
        f"Exact match: {np.array_equal(replay, reference)}"
    )

env.close()

print("\nReplay validation complete.")
