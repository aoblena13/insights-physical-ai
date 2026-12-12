
import csv
import json
from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

# Start with one episode
EPISODE_NUM = 2

episode_name = f"episode_{EPISODE_NUM:03d}"

data = np.load(
    f"results/week5/dataset/{episode_name}.npz"
)

# Find which split this episode belongs to
with open("results/week7/dataset_splits.json") as f:
    splits = json.load(f)

split = next(
    name for name, episodes in splits.items()
    if episode_name in episodes
)

# Create output folders
output = Path("results/week7")
image_dir = output / "images" / split / episode_name
image_dir.mkdir(parents=True, exist_ok=True)

label_dir = output / "labels"
label_dir.mkdir(parents=True, exist_ok=True)

rows = []

# Create the same simulation environment
env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

env.unwrapped.target_in_the_air = False


def save_pair(step, obs):
    # Image and XYZ come from the same simulation state
    image = env.render()
    xyz = obs["observation"][:3].copy()

    image_path = image_dir / f"step_{step:03d}.png"

    # OpenCV saves images in BGR order
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(image_path), bgr):
        raise RuntimeError(f"Could not save {image_path}")

    rows.append([
        episode_name,
        split,
        step,
        image_path.as_posix(),
        *xyz
    ])


try:
    obs, info = env.reset(seed=int(data["seed"]))

    # Capture the initial state (step 0)
    save_pair(0, obs)

    # Capture each state after its corresponding action
    for step, action in enumerate(data["actions"], start=1):
        obs, reward, terminated, truncated, info = env.step(action)
        save_pair(step, obs)

finally:
    env.close()

# Save labels
csv_path = label_dir / f"{episode_name}.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "episode", "split", "step",
        "image_path", "x", "y", "z"
    ])

    writer.writerows(rows)

print("Episode:", episode_name)
print("Split:", split)
print("Images saved:", len(rows))
print("Labels saved:", len(rows))
print("Label file:", csv_path)
print("First XYZ:", rows[0][4:])
