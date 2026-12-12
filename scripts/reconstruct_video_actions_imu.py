
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load tracked video positions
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

# Load action commands and ground truth
with np.load("results/week5/dataset/episode_002.npz") as ep:
    actions = ep["actions"].copy()
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

ground_truth = observations[steps, :3]

# Load virtual IMU
with np.load(folder / "virtual_imu.npz") as imu:
    acceleration = imu["acceleration"].copy()
    dt = float(imu["dt"])
    imu_seed = int(imu["seed"])
    noise_std = float(imu["noise_std"])

if seed != imu_seed:
    raise ValueError("Episode and IMU seeds do not match")

if not np.array_equal(steps[:2], [0, 1]):
    raise ValueError("Video steps 0 and 1 are required")

if len(acceleration) != len(actions) + 1:
    raise ValueError("Unexpected IMU sample count")

# ---------------------------------------
# Recreate camera geometry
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
# Initial position calibration
# ---------------------------------------

initial_xyz = ground_truth[0]
delta = initial_xyz - cam_pos

initial_depth = np.dot(delta, forward)

initial_pixel = np.array([
    240 + focal * np.dot(delta, right) / initial_depth,
    240 - focal * np.dot(delta, up) / initial_depth
])

pixel_offset = initial_pixel - pixels[0]

def backproject(pixel, depth):
    u, v = pixel + pixel_offset

    x_cam = (u - 240) * depth / focal
    y_cam = -(v - 240) * depth / focal

    return (
        cam_pos
        + forward * depth
        + right * x_cam
        + up * y_cam
    )

# ---------------------------------------
# 1. Action-based depth estimate
# ---------------------------------------

ACTION_SCALE = 0.05

action_displacement = np.zeros(
    (len(actions) + 1, 3)
)

for i, action in enumerate(actions):
    action_displacement[i + 1] = (
        action_displacement[i]
        + ACTION_SCALE * action[:3]
    )

action_depths = (
    initial_depth
    + action_displacement @ forward
)

# ---------------------------------------
# 2. Estimate initial velocity from
#    video + action-derived depth
# ---------------------------------------

position_0 = backproject(
    pixels[0], action_depths[0]
)

position_1 = backproject(
    pixels[1], action_depths[1]
)

estimated_initial_velocity = (
    position_1 - position_0
) / dt

# ---------------------------------------
# 3. Integrate virtual IMU measurements
# ---------------------------------------

velocity = np.zeros_like(acceleration)
displacement = np.zeros_like(acceleration)

velocity[0] = estimated_initial_velocity

for i in range(1, len(acceleration)):

    velocity[i] = (
        velocity[i - 1]
        + 0.5
        * (acceleration[i - 1] + acceleration[i])
        * dt
    )

    displacement[i] = (
        displacement[i - 1]
        + 0.5
        * (velocity[i - 1] + velocity[i])
        * dt
    )

imu_depths = (
    initial_depth
    + displacement @ forward
)

# ---------------------------------------
# 4. Combine action and IMU depths
# ---------------------------------------

# Simple fixed-weight fusion baseline.
# We are NOT tuning weights using ground truth.
ACTION_WEIGHT = 0.5
IMU_WEIGHT = 0.5

combined_depths = (
    ACTION_WEIGHT * action_depths
    + IMU_WEIGHT * imu_depths
)

reconstructed = np.array([
    backproject(pixel, combined_depths[step])
    for step, pixel in zip(steps, pixels)
])

errors = np.linalg.norm(
    reconstructed - ground_truth,
    axis=1
)

# ---------------------------------------
# Compare all results
# ---------------------------------------

def mean_saved_error(filename):
    with open(folder / filename, newline="") as f:
        saved = list(csv.DictReader(f))

    errors_by_step = {
        int(row["step"]): float(row["error_m"])
        for row in saved
    }

    return np.mean([
        errors_by_step[int(step)]
        for step in steps
    ])

video_error = mean_saved_error(
    "reconstructed_gripper_xyz.csv"
)

actions_error = mean_saved_error(
    "video_actions_reconstruction.csv"
)

print("\nWEEK 6 - VIDEO + ACTIONS + VIRTUAL IMU")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print("IMU noise:", noise_std, "m/s^2")
print(
    "Estimated initial velocity:",
    estimated_initial_velocity
)
print("Fusion weights: 50% actions, 50% IMU")

print("\nRECONSTRUCTION COMPARISON")
print("--------------------------------")
print(f"Video only: {video_error:.4f} m")
print(f"Video + actions: {actions_error:.4f} m")
print(
    f"Video + actions + IMU: "
    f"{errors.mean():.4f} m"
)
print(f"Combined maximum error: {errors.max():.4f} m")

improvement = (
    (actions_error - errors.mean())
    / actions_error
    * 100
)

print(
    f"Improvement over actions: "
    f"{improvement:.1f}%"
)

# Save results
output = folder / "video_actions_imu_reconstruction.csv"

with open(output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "step",
        "estimated_x", "estimated_y", "estimated_z",
        "actual_x", "actual_y", "actual_z",
        "action_depth", "imu_depth",
        "combined_depth", "error_m"
    ])

    for i, step in enumerate(steps):
        writer.writerow([
            int(step),
            *reconstructed[i],
            *ground_truth[i],
            action_depths[step],
            imu_depths[step],
            combined_depths[step],
            errors[i]
        ])

print("Saved:", output)
