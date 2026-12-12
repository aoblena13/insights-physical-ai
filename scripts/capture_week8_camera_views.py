
from pathlib import Path
import csv
import json

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from PIL import Image

gym.register_envs(gymnasium_robotics)

source = np.load("results/week5/dataset/episode_042.npz")
seed = int(source["seed"])
actions = source["actions"]

folder = Path("results/week8/camera_angle/episode_042")
folder.mkdir(parents=True, exist_ok=True)

views = {
    "front": (90, -30),
    "45_degree": (135, -30),
    "side": (180, -30),
    "overhead": (135, -89),
}

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array"
)

observation, info = env.reset(seed=seed)

model = env.unwrapped.model
data = env.unwrapped.data

renderer = mujoco.Renderer(
    model, height=480, width=480
)

cameras = {}

for name, (azimuth, elevation) in views.items():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [1.3, 0.75, 0.45]
    camera.distance = 2.3
    camera.azimuth = azimuth
    camera.elevation = elevation
    cameras[name] = camera

rows = []

try:
    for step in range(len(actions) + 1):

        xyz = observation["observation"][:3].copy()

        rows.append({
            "step": step,
            "x": float(xyz[0]),
            "y": float(xyz[1]),
            "z": float(xyz[2])
        })

        # Capture the original camera as a control.
        original = env.render()
        path = folder / "original" / f"step_{step:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(original).save(path)

        # Capture all four additional views.
        for name, camera in cameras.items():
            renderer.update_scene(data, camera=camera)
            image = renderer.render().copy()

            path = folder / name / f"step_{step:03d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(path)

        if step < len(actions):
            observation, reward, terminated, truncated, info = (
                env.step(actions[step])
            )

finally:
    renderer.close()
    env.close()

# Save positions from this exact replay.
with open(folder / "ground_truth.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["step", "x", "y", "z"]
    )
    writer.writeheader()
    writer.writerows(rows)

with open(folder / "camera_settings.json", "w") as f:
    json.dump(
        {
            "seed": seed,
            "resolution": [480, 480],
            "camera_distance": 2.3,
            "camera_lookat": [1.3, 0.75, 0.45],
            "views": views
        },
        f,
        indent=2
    )

# Diagnostic only: compare with the older recording.
old_xyz = source["observations"][:, :3]
new_xyz = np.array([
    [r["x"], r["y"], r["z"]] for r in rows
])

difference = np.linalg.norm(
    new_xyz - old_xyz, axis=1
)

print("Episode:", "episode_042")
print("Seed:", seed)
print("Actions:", len(actions))
print("Captured steps:", len(rows))
print("Camera views:", len(cameras) + 1)
print("Total images:", len(rows) * (len(cameras) + 1))
print("Maximum difference from old XYZ:",
      round(float(difference.max()) * 100, 4), "cm")
print("Saved:", folder)
