
import csv
import numpy as np
from pathlib import Path

folder = Path("results/week6")

# Load existing reconstruction results
with open(folder / "reconstructed_gripper_xyz.csv", newline="") as f:
    rows = list(csv.DictReader(f))

actual = np.array([
    [float(r["actual_x"]), float(r["actual_y"]), float(r["actual_z"])]
    for r in rows
])

estimated = np.array([
    [float(r["estimated_x"]), float(r["estimated_y"]), float(r["estimated_z"])]
    for r in rows
])

# Recreate the viewing direction from our camera settings
import gymnasium as gym
import gymnasium_robotics
import mujoco

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4")
env.reset(seed=1001)

camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

scene = mujoco.MjvScene(env.unwrapped.model, maxgeom=1000)
option = mujoco.MjvOption()

mujoco.mjv_updateScene(
    env.unwrapped.model,
    env.unwrapped.data,
    option,
    None,
    camera,
    mujoco.mjtCatBit.mjCAT_ALL,
    scene
)

forward = np.array(scene.camera[0].forward)
forward /= np.linalg.norm(forward)

env.close()

# Error vector between reconstructed and actual XYZ
error_vectors = estimated - actual

# Error parallel to camera viewing direction
depth_error_signed = error_vectors @ forward
depth_error = np.abs(depth_error_signed)

# Error perpendicular to camera viewing direction
lateral_vectors = (
    error_vectors
    - depth_error_signed[:, None] * forward
)

lateral_error = np.linalg.norm(lateral_vectors, axis=1)

# Total 3D error
total_error = np.linalg.norm(error_vectors, axis=1)

# Fraction of total squared error attributable to depth
depth_fraction = (
    np.sum(depth_error ** 2)
    / np.sum(total_error ** 2)
) * 100

print("\nWEEK 6 - 3D ERROR DECOMPOSITION")
print("--------------------------------")
print("Positions analyzed:", len(rows))

print(f"Mean total error: {total_error.mean():.4f} m")
print(f"Mean depth error: {depth_error.mean():.4f} m")
print(f"Mean lateral error: {lateral_error.mean():.4f} m")

print(f"Maximum depth error: {depth_error.max():.4f} m")
print(f"Maximum lateral error: {lateral_error.max():.4f} m")

print(f"Depth contribution (squared error): {depth_fraction:.1f}%")
