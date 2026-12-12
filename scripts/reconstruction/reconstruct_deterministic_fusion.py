
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# ---------------------------------------
# Load video tracking
# ---------------------------------------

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

# ---------------------------------------
# Load actions, virtual IMU, evaluation XYZ
# ---------------------------------------

with np.load("results/week5/dataset/episode_002.npz") as ep:
    actions = ep["actions"].copy()
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

with np.load(folder / "virtual_imu.npz") as imu:
    acceleration = imu["acceleration"].copy()
    dt = float(imu["dt"])
    imu_seed = int(imu["seed"])
    noise_std = float(imu["noise_std"])

if seed != imu_seed:
    raise ValueError("Episode and IMU seeds do not match")

if steps[0] != 0:
    raise ValueError("Initial video step must be 0")

if len(acceleration) != len(actions) + 1:
    raise ValueError("Unexpected IMU length")

# Evaluation only, except initial calibration
actual_xyz = observations[steps, :3]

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
# Initial calibration
# ---------------------------------------

initial_xyz = observations[0, :3]
delta = initial_xyz - cam_pos

initial_depth = np.dot(delta, forward)

initial_pixel = np.array([
    240 + focal * np.dot(delta, right) / initial_depth,
    240 - focal * np.dot(delta, up) / initial_depth
])

pixel_offset = initial_pixel - pixels[0]

# ---------------------------------------
# ACTIONS: estimate initial velocity
# ---------------------------------------

ACTION_SCALE = 0.05

# Treat the first action as a nominal displacement
# over one simulation step.
# This is an approximation, not measured velocity.
initial_velocity = (
    ACTION_SCALE * actions[0, :3] / dt
)

# ---------------------------------------
# IMU: propagate velocity and displacement
# ---------------------------------------

velocity = np.zeros_like(acceleration)
displacement = np.zeros_like(acceleration)

velocity[0] = initial_velocity

for i in range(1, len(acceleration)):

    a_avg = 0.5 * (
        acceleration[i - 1] + acceleration[i]
    )

    velocity[i] = velocity[i - 1] + a_avg * dt

    displacement[i] = (
        displacement[i - 1]
        + velocity[i - 1] * dt
        + 0.5 * a_avg * dt**2
    )

estimated_depths = (
    initial_depth + displacement @ forward
)

# ---------------------------------------
# VIDEO: back-project using estimated depth
# ---------------------------------------

reconstructed = []

for step, (u, v) in zip(steps, pixels):

    depth = estimated_depths[step]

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
    reconstructed - actual_xyz,
    axis=1
)

# ---------------------------------------
# Compare reconstruction methods
# ---------------------------------------

def mean_saved_error(filename):
    with open(folder / filename, newline="") as f:
        saved = list(csv.DictReader(f))

    lookup = {
        int(row["step"]): float(row["error_m"])
        for row in saved
    }

    return np.mean([
        lookup[int(step)]
        for step in steps
    ])

video_error = mean_saved_error(
    "reconstructed_gripper_xyz.csv"
)

actions_error = mean_saved_error(
    "video_actions_reconstruction.csv"
)

print("\nWEEK 6 - DETERMINISTIC SENSOR FUSION")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print("IMU noise:", noise_std, "m/s^2")
print("Initial velocity from first action:", initial_velocity)

print("\nRECONSTRUCTION COMPARISON")
print("--------------------------------")
print(f"Video only: {video_error:.4f} m")
print(f"Video + actions: {actions_error:.4f} m")
print(f"Deterministic fusion: {errors.mean():.4f} m")
print(f"Fusion maximum error: {errors.max():.4f} m")

improvement = (
    (actions_error - errors.mean())
    / actions_error * 100
)

print(f"Improvement over actions: {improvement:.1f}%")

# ---------------------------------------
# Save results
# ---------------------------------------

output = folder / "deterministic_fusion_reconstruction.csv"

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
            *actual_xyz[i],
            estimated_depths[step],
            errors[i]
        ])

print("Saved:", output)
