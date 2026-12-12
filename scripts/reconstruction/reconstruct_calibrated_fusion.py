
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")
dataset = Path("results/week5/dataset/episode_002.npz")

# Load video tracking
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

# Load episode, action model, and virtual IMU
with np.load(dataset) as ep:
    actions = ep["actions"][:, :3].copy()
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

with np.load(folder / "action_model.npz") as model_file:
    coefficients = model_file["coefficients"].copy()

with np.load(folder / "virtual_imu.npz") as imu:
    acceleration = imu["acceleration"].copy()
    dt = float(imu["dt"])
    imu_seed = int(imu["seed"])
    noise_std = float(imu["noise_std"])

if seed != imu_seed:
    raise ValueError("Episode and IMU seeds differ")

if len(acceleration) != len(actions) + 1:
    raise ValueError("Unexpected IMU sample count")

if steps[0] != 0 or np.max(steps) > len(actions):
    raise ValueError("Invalid tracked steps")

# Ground truth: initial calibration and final evaluation only
actual_xyz = observations[steps, :3]
initial_xyz = observations[0, :3]

# ---------------------------------------
# 1. Predict movement from every action
# ---------------------------------------

previous_actions = np.vstack([
    np.zeros((1, 3)),
    actions[:-1]
])

features = np.column_stack([
    actions,
    previous_actions,
    np.ones(len(actions))
])

action_movements = features @ coefficients

# ---------------------------------------
# 2. Use IMU to correct motion locally
# ---------------------------------------

# Compare IMU acceleration against the
# acceleration implied by the action model.
#
# We apply the difference as a small
# per-step displacement correction.
#
# This is a simple heuristic baseline,
# not a full physical sensor-fusion model.

corrected_movements = action_movements.copy()

for i in range(1, len(actions)):
    action_acceleration = (
        action_movements[i] - action_movements[i - 1]
    ) / dt**2

    imu_acceleration = acceleration[i]

    acceleration_difference = (
        imu_acceleration - action_acceleration
    )

    corrected_movements[i] += (
        0.5 * acceleration_difference * dt**2
    )

# Predict trajectories from initial position
action_xyz = np.vstack([
    initial_xyz,
    initial_xyz + np.cumsum(action_movements, axis=0)
])

fused_xyz_prediction = np.vstack([
    initial_xyz,
    initial_xyz + np.cumsum(corrected_movements, axis=0)
])

# ---------------------------------------
# 3. Recreate camera geometry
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

scene = mujoco.MjvScene(
    env.unwrapped.model, maxgeom=1000
)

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
# 4. Calibrate video using initial XYZ
# ---------------------------------------

delta = initial_xyz - cam_pos
initial_depth = np.dot(delta, forward)

initial_pixel = np.array([
    240 + focal * np.dot(delta, right) / initial_depth,
    240 - focal * np.dot(delta, up) / initial_depth
])

pixel_offset = initial_pixel - pixels[0]

def reconstruct_from_video(pixel, depth):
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
# 5. Use video to constrain XYZ
# ---------------------------------------

action_depths = (
    action_xyz[steps] - cam_pos
) @ forward

fused_depths = (
    fused_xyz_prediction[steps] - cam_pos
) @ forward

video_action_xyz = np.array([
    reconstruct_from_video(pixel, depth)
    for pixel, depth in zip(pixels, action_depths)
])

video_fused_xyz = np.array([
    reconstruct_from_video(pixel, depth)
    for pixel, depth in zip(pixels, fused_depths)
])

# ---------------------------------------
# 6. Evaluate all methods
# ---------------------------------------

def mean_error(predicted):
    return np.linalg.norm(
        predicted - actual_xyz, axis=1
    ).mean()

action_only_error = mean_error(action_xyz[steps])
video_action_error = mean_error(video_action_xyz)

fused_errors = np.linalg.norm(
    video_fused_xyz - actual_xyz, axis=1
)

print("\nWEEK 6 - CALIBRATED SENSOR FUSION")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print("IMU noise:", noise_std, "m/s^2")

print("\nRECONSTRUCTION COMPARISON")
print("--------------------------------")
print(
    f"Calibrated actions only: "
    f"{action_only_error:.4f} m"
)
print(
    f"Video + calibrated actions: "
    f"{video_action_error:.4f} m"
)
print(
    f"Video + actions + IMU: "
    f"{fused_errors.mean():.4f} m"
)
print(
    f"Maximum combined error: "
    f"{fused_errors.max():.4f} m"
)

difference = (
    video_action_error - fused_errors.mean()
)

print(
    f"Change from adding IMU: "
    f"{difference:+.4f} m"
)

# ---------------------------------------
# 7. Save final experiment
# ---------------------------------------

output = folder / "calibrated_fusion_reconstruction.csv"

with open(output, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "step",
        "estimated_x",
        "estimated_y",
        "estimated_z",
        "actual_x",
        "actual_y",
        "actual_z",
        "error_m"
    ])

    for i, step in enumerate(steps):
        writer.writerow([
            int(step),
            *video_fused_xyz[i],
            *actual_xyz[i],
            fused_errors[i]
        ])

print("Saved:", output)
