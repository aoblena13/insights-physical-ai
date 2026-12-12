
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import matplotlib.pyplot as plt

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load our existing reconstruction results
with open(folder / "reconstructed_gripper_xyz.csv", newline="") as f:
    rows = list(csv.DictReader(f))

steps = np.array([int(r["step"]) for r in rows])
errors = np.array([float(r["error_m"]) for r in rows])

# Load saved ground-truth XYZ positions
with np.load("results/week5/dataset/episode_002.npz") as ep:
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

gripper_xyz = observations[steps, 0:3]

# Recreate our camera configuration
env = gym.make("FetchPickAndPlace-v4")
env.unwrapped.target_in_the_air = False
env.reset(seed=seed)

model = env.unwrapped.model
data = env.unwrapped.data

camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

scene = mujoco.MjvScene(model, maxgeom=1000)
option = mujoco.MjvOption()

mujoco.mjv_updateScene(
    model, data, option, None, camera,
    mujoco.mjtCatBit.mjCAT_ALL, scene
)

cam_pos = np.array(scene.camera[0].pos)
forward = np.array(scene.camera[0].forward)
forward /= np.linalg.norm(forward)

env.close()

# Calculate actual camera-relative depth
actual_depths = np.array([
    np.dot(xyz - cam_pos, forward)
    for xyz in gripper_xyz
])

initial_depth = actual_depths[0]

# Compare actual depth with our fixed-depth assumption
depth_changes = np.abs(actual_depths - initial_depth)

print("\nWEEK 6 - DEPTH DIAGNOSTIC")
print("--------------------------------")
print(f"Assumed fixed depth: {initial_depth:.4f} m")
print(f"Minimum actual depth: {actual_depths.min():.4f} m")
print(f"Maximum actual depth: {actual_depths.max():.4f} m")
print(f"Mean absolute depth change: {depth_changes.mean():.4f} m")
print(f"Maximum absolute depth change: {depth_changes.max():.4f} m")
print(f"Mean reconstruction error: {errors.mean():.4f} m")

# Plot depth variation across the episode
plt.figure(figsize=(9, 5))

plt.plot(steps, actual_depths, label="Actual depth")

plt.axhline(
    initial_depth,
    linestyle="--",
    label="Assumed fixed depth"
)

plt.xlabel("Simulation Step")
plt.ylabel("Camera-relative depth (m)")
plt.title("Actual vs. Assumed Gripper Depth")
plt.legend()
plt.grid(True)
plt.tight_layout()

output = folder / "depth_diagnostic.png"
plt.savefig(output, dpi=160)
plt.close()

print("Saved graph:", output)
