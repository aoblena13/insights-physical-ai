
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load the gripper's tracked image positions
with open(folder / "insights_tracking_comparison.csv", newline="") as f:
    rows = list(csv.DictReader(f))

steps = np.array([int(r["step"]) for r in rows])
pixels = np.array([
    [float(r["recorded_x"]), float(r["recorded_y"])]
    for r in rows
])

# Load ground truth for evaluation
with np.load("results/week5/dataset/episode_002.npz") as ep:
    ground_truth = ep["observations"][steps, :3].copy()
    seed = int(ep["seed"])

# Recreate the calibrated camera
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

cam = scene.camera[0]

cam_pos = np.array(cam.pos)
forward = np.array(cam.forward)
up = np.array(cam.up)

forward /= np.linalg.norm(forward)
up /= np.linalg.norm(up)

right = np.cross(forward, up)
right /= np.linalg.norm(right)

WIDTH = 480
HEIGHT = 480

focal = (
    HEIGHT * cam.frustum_near
    / (cam.frustum_top - cam.frustum_bottom)
)

# Calibrate at step 0 only
if steps[0] != 0:
    raise ValueError("Step 0 is required for calibration")

initial_xyz = ground_truth[0]
initial_depth = np.dot(initial_xyz - cam_pos, forward)

# Project the actual initial grip position into the image
initial_delta = initial_xyz - cam_pos

projected_initial = np.array([
    WIDTH / 2 + focal * np.dot(initial_delta, right) / initial_depth,
    HEIGHT / 2 - focal * np.dot(initial_delta, up) / initial_depth
])

# Account for the fact that we tracked the housing center,
# not the exact robot0:grip site
pixel_offset = projected_initial - pixels[0]

print("\nWEEK 6 - FIXED-DEPTH RECONSTRUCTION")
print("--------------------------------")
print(f"Initial depth: {initial_depth:.4f} m")
print("Initial pixel correction:", pixel_offset)

reconstructed = []

for u, v in pixels:

    # Approximate grip pixel from housing detection
    grip_u = u + pixel_offset[0]
    grip_v = v + pixel_offset[1]

    # Convert image coordinates into camera-relative coordinates
    x_cam = (grip_u - WIDTH / 2) * initial_depth / focal
    y_cam = -(grip_v - HEIGHT / 2) * initial_depth / focal

    # Convert into world XYZ
    xyz = (
        cam_pos
        + forward * initial_depth
        + right * x_cam
        + up * y_cam
    )

    reconstructed.append(xyz)

env.close()

reconstructed = np.array(reconstructed)

# Calculate 3D reconstruction errors
errors = np.linalg.norm(
    reconstructed - ground_truth,
    axis=1
)

print("\nRECONSTRUCTION RESULTS")
print("--------------------------------")
print("Positions reconstructed:", len(reconstructed))
print(f"Mean 3D error: {errors.mean():.4f} m")
print(f"Median 3D error: {np.median(errors):.4f} m")
print(f"Maximum 3D error: {errors.max():.4f} m")

# Save results
output = folder / "reconstructed_gripper_xyz.csv"

with open(output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "step",
        "estimated_x", "estimated_y", "estimated_z",
        "actual_x", "actual_y", "actual_z",
        "error_m"
    ])

    for i, step in enumerate(steps):
        writer.writerow([
            step,
            *reconstructed[i],
            *ground_truth[i],
            errors[i]
        ])

print("Saved:", output)
