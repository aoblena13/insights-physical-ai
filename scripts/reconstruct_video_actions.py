
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load INSIGHTS tracking results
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

# Recreate camera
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

if steps[0] != 0:
    raise ValueError("Step 0 is required")

initial_xyz = ground_truth[0]

initial_delta = initial_xyz - cam_pos
initial_depth = np.dot(initial_delta, forward)

initial_pixel = np.array([
    240 + focal * np.dot(initial_delta, right) / initial_depth,
    240 - focal * np.dot(initial_delta, up) / initial_depth
])

# Correct housing pixel to approximate grip pixel
pixel_offset = initial_pixel - pixels[0]

# ---------------------------------------
# Estimate movement from actions
# ---------------------------------------

# Approximate commanded displacement scale
# Fetch position commands are scaled by 0.05 m.
# Actual motion can differ due to robot dynamics.
ACTION_SCALE = 0.05

# Cumulative estimated displacement at each state
displacements = np.zeros((len(actions) + 1, 3))

for i, action in enumerate(actions):
    displacements[i + 1] = (
        displacements[i]
        + ACTION_SCALE * action[:3]
    )

# Estimate depth using action history
estimated_depths = np.array([
    initial_depth
    + np.dot(displacements[step], forward)
    for step in steps
])

# ---------------------------------------
# Reconstruct XYZ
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
# Compare against previous baseline
# ---------------------------------------

with open(folder / "reconstructed_gripper_xyz.csv", newline="") as f:
    baseline_rows = list(csv.DictReader(f))

baseline_errors_by_step = {
    int(row["step"]): float(row["error_m"])
    for row in baseline_rows
}

baseline_errors = np.array([
    baseline_errors_by_step[int(step)]
    for step in steps
])

print("\nWEEK 6 - VIDEO + ACTIONS")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print("Action scale:", ACTION_SCALE)

print("\nRECONSTRUCTION COMPARISON")
print("--------------------------------")
print(
    f"Video only mean error: "
    f"{baseline_errors.mean():.4f} m"
)

print(
    f"Video + actions mean error: "
    f"{errors.mean():.4f} m"
)

print(
    f"Video + actions max error: "
    f"{errors.max():.4f} m"
)

improvement = (
    (baseline_errors.mean() - errors.mean())
    / baseline_errors.mean() * 100
)

print(f"Relative improvement: {improvement:.1f}%")

# Save reconstructed positions
output = folder / "video_actions_reconstruction.csv"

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
            step,
            *reconstructed[i],
            *ground_truth[i],
            estimated_depths[i],
            errors[i]
        ])

print("Saved:", output)
