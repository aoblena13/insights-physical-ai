from pathlib import Path
import json
import numpy as np
import pandas as pd
import gymnasium as gym
import gymnasium_robotics
import mujoco
from PIL import Image

gym.register_envs(gymnasium_robotics)

root = Path("results/week8/camera_angle")
root.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv("results/week7/dataset_image_summary.csv")

views = {
    "front": (90, -30),
    "45_degree": (135, -30),
    "side": (180, -30),
    "overhead": (135, -89),
}

cameras = {}

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array"
)

model = env.unwrapped.model
data = env.unwrapped.data

renderer = mujoco.Renderer(
    model, height=480, width=480
)

for name, (azimuth, elevation) in views.items():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [1.3, 0.75, 0.45]
    camera.distance = 2.3
    camera.azimuth = azimuth
    camera.elevation = elevation
    cameras[name] = camera

total_images = 0
total_steps = 0

try:
    for number, row in enumerate(summary.itertuples(), start=1):
        episode = row.episode
        split = row.split

        source = np.load(
            Path("results/week5/dataset") / f"{episode}.npz"
        )

        seed = int(source["seed"])
        actions = source["actions"]

        observation, info = env.reset(seed=seed)

        episode_folder = root / episode
        episode_folder.mkdir(parents=True, exist_ok=True)

        labels = []

        for step in range(len(actions) + 1):

            xyz = observation["observation"][:3].copy()

            labels.append({
                "episode": episode,
                "split": split,
                "step": step,
                "x": float(xyz[0]),
                "y": float(xyz[1]),
                "z": float(xyz[2])
            })

            # Original camera
            image = env.render()
            path = (
                episode_folder / "original"
                / f"step_{step:03d}.png"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(path)

            # Four additional viewpoints
            for name, camera in cameras.items():
                renderer.update_scene(data, camera=camera)

                image = renderer.render().copy()

                path = (
                    episode_folder / name
                    / f"step_{step:03d}.png"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(path)

            if step < len(actions):
                observation, _, _, _, _ = env.step(actions[step])

        # Ground truth from this exact replay
        pd.DataFrame(labels).to_csv(
            episode_folder / "ground_truth.csv",
            index=False
        )

        total_steps += len(labels)
        total_images += len(labels) * 5

        print(
            f"{number:3d}/100 | {episode} | "
            f"{split} | {len(labels)} steps | "
            "5 cameras",
            flush=True
        )

finally:
    renderer.close()
    env.close()

with open(root / "camera_settings.json", "w") as f:
    json.dump({
        "views": views,
        "distance": 2.3,
        "lookat": [1.3, 0.75, 0.45],
        "resolution": [480, 480],
        "simulation_hz": 25
    }, f, indent=2)

print("\nCAMERA DATASET COMPLETE")
print("Episodes:", len(summary))
print("Simulation states:", total_steps)
print("Total images:", total_images)
print("Camera viewpoints: 5")