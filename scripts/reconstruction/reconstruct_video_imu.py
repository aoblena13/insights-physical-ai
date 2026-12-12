
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load recorded video tracking positions
with open(folder / "insights_tracking_comparison.csv", newline="") as f:
    rows = sorted(
        csv.DictReader(f),
        key=lambda r: int(r["step"])
    )

steps = np.array([int(r["step"]) for r in rows])

pixels = np.array([
    [float(r["recorded_x"]), float(r["recorded_y"])]
    for r in rows
])

# Load virtual acceleration measurements
with np.load(folder / "virtual_imu.npz") as imu:
    acceleration = imu["acceleration"].copy()
    dt = float(imu["dt"])
    imu_seed = int(imu["seed"])

# Load ground truth for calibration and evaluation
with np.load("results/week5/dataset/episode_002.npz") as ep:
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

ground_truth = observations[steps, :3]

# DIAGNOSTIC ONLY:
# Use the first two true positions to estimate initial velocity.
initial_velocity = (
    observations[1, :3] - observations[0, :3]
) / dt

if seed != imu_seed:
    raise ValueError("IMU and episode seeds do not match")

if steps[0] != 0:
    raise ValueError("Step 0 is required for calibration")

# ---------------------------------------
# Camera geometry
# ---------------------------------------

env = gym.make("FetchPickAndPlace-v4")
env.unwrapped.target_in_the_air = False
env.reset(seed=seed)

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

cam = scene.camera[0]

cam_pos = np.array(cam.pos)
forward = np.array(cam.forward)
up = np.array(cam.up)

forward /= np.linalg.norm(forward)
up /= np.linalg.norm(up)

right = np.cross(forward, up)
right /= np.linalg.norm(right)

focal = (
    480 * cam.frustum_near
    / (cam.frustum_top - cam.frustum_bottom)
)

env.close()

# ---------------------------------------
# Initial-frame calibration
# ---------------------------------------

initial_xyz = ground_truth[0]
delta = initial_xyz - cam_pos

initial_depth = np.dot(delta, forward)

initial_pixel = np.array([
    240 + focal * np.dot(delta, right) / initial_depth,
    240 - focal * np.dot(delta, up) / initial_depth
])

pixel_offset = initial_pixel - pixels[0]

# ---------------------------------------
# Integrate virtual acceleration
# ---------------------------------------

velocity = np.zeros_like(acceleration)
displacement = np.zeros_like(acceleration)

# NEW: Use known initial velocity for this diagnostic
velocity[0] = initial_velocity

for i in range(1, len(acceleration)):

    velocity[i] = (
        velocity[i - 1]
        + 0.5 * (acceleration[i - 1] + acceleration[i]) * dt
    )

    displacement[i] = (
        displacement[i - 1]
        + 0.5 * (velocity[i - 1] + velocity[i]) * dt
    )

# Convert estimated movement into camera-relative depth
estimated_depths = (
    initial_depth + displacement[steps] @ forward
)

# ---------------------------------------
# Reconstruct XYZ from pixels and depth
# ---------------------------------------

reconstructed = []

for (u, v), depth in zip(pixels, estimated_depths):

    grip_u = u + pixel_offset[0]
    grip_v = v + pixel_offset[1]

    x_cam = (grip_u - 240) * depth / focal
    y_cam = -(grip_v - 240) * depth / focal

    xyz = (
        cam_pos
        + forward * depth
        + right * x_cam
        + up * y_cam
    )

    reconstructed.append(xyz)

reconstructed = np.array(reconstructed)

errors = np.linalg.norm(
    reconstructed - ground_truth,
    axis=1
)

# ---------------------------------------
# Compare with video-only baseline
# ---------------------------------------

with open(folder / "reconstructed_gripper_xyz.csv", newline="") as f:
    baseline_rows = list(csv.DictReader(f))

baseline_by_step = {
    int(row["step"]): float(row["error_m"])
    for row in baseline_rows
}

baseline_errors = np.array([
    baseline_by_step[int(step)]
    for step in steps
])

print("\nWEEK 6 - VIDEO + VIRTUAL IMU")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print("Initial velocity:", initial_velocity)
print("Initial velocity source: ground truth (diagnostic only)")

print("\nRECONSTRUCTION COMPARISON")
print("--------------------------------")

print(f"Video only mean error: {baseline_errors.mean():.4f} m")
print(f"Video + IMU mean error: {errors.mean():.4f} m")
print(f"Video + IMU max error: {errors.max():.4f} m")

improvement = (
    (baseline_errors.mean() - errors.mean())
    / baseline_errors.mean()
) * 100

print(f"Relative improvement: {improvement:.1f}%")

# Save diagnostic results separately
output = folder / "video_imu_initial_velocity_diagnostic.csv"

with open(output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "step",
        "estimated_x", "estimated_y", "estimated_z",
        "actual_x", "actual_y", "actual_z",
        "estimated_depth", "error_m"
    ])

    for i, step in enumerate(steps):
        writer.writerow([
            int(step),
            *reconstructed[i],
            *ground_truth[i],
            estimated_depths[i],
            errors[i]
        ])

print("Saved:", output)
