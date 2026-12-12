import csv
import json
from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

DATASET_DIR = Path("results/week5/dataset")
SPLIT_FILE = Path("results/week7/dataset_splits.json")
OUTPUT_DIR = Path("results/week7")

# Load split definitions
with open(SPLIT_FILE, "r") as f:
    splits = json.load(f)

# Create output folders
images_root = OUTPUT_DIR / "images"
labels_root = OUTPUT_DIR / "labels"
images_root.mkdir(parents=True, exist_ok=True)
labels_root.mkdir(parents=True, exist_ok=True)

summary_rows = []

def generate_episode_images(episode_name, split_name):
    data_path = DATASET_DIR / f"{episode_name}.npz"
    data = np.load(data_path)

    image_dir = images_root / split_name / episode_name
    image_dir.mkdir(parents=True, exist_ok=True)

    csv_path = labels_root / f"{episode_name}.csv"
    rows = []

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=100
    )
    env.unwrapped.target_in_the_air = False

    def save_pair(step, obs):
        image = env.render()
        xyz = obs["observation"][:3].copy()

        image_path = image_dir / f"step_{step:03d}.png"

        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(image_path), bgr)
        if not ok:
            raise RuntimeError(f"Failed to save image: {image_path}")

        rows.append([
            episode_name,
            split_name,
            step,
            image_path.as_posix(),
            float(xyz[0]),
            float(xyz[1]),
            float(xyz[2])
        ])

    try:
        obs, info = env.reset(seed=int(data["seed"]))

        # Save initial state
        save_pair(0, obs)

        # Replay all saved actions
        for step, action in enumerate(data["actions"], start=1):
            obs, reward, terminated, truncated, info = env.step(action)
            save_pair(step, obs)

    finally:
        env.close()

    # Save CSV for this episode
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode",
            "split",
            "step",
            "image_path",
            "x",
            "y",
            "z"
        ])
        writer.writerows(rows)

    return len(rows), csv_path


print("\nWEEK 7 - FULL IMAGE DATASET")
print("--------------------------------")

for split_name, episode_list in splits.items():
    for episode_name in episode_list:
        count, csv_path = generate_episode_images(
            episode_name,
            split_name
        )

        summary_rows.append([
            episode_name,
            split_name,
            count,
            csv_path.as_posix()
        ])

        print(
            f"{episode_name} | "
            f"{split_name} | "
            f"{count} image-label pairs"
        )

# Save summary
summary_path = OUTPUT_DIR / "dataset_image_summary.csv"
with open(summary_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "episode",
        "split",
        "num_pairs",
        "label_csv"
    ])
    writer.writerows(summary_rows)

print("\nDONE")
print("--------------------------------")
print("Episodes processed:", len(summary_rows))
print("Summary file:", summary_path)