
import csv
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import matplotlib.pyplot as plt

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")

# Load measured template scales
with open(folder / "gripper_scale_measurements.csv", newline="") as f:
    rows = sorted(
        csv.DictReader(f),
        key=lambda r: int(r["step"])
    )

steps = np.array([int(r["step"]) for r in rows])
scales = np.array([float(r["scale"]) for r in rows])

# Load ground truth ONLY for evaluation
with np.load("results/week5/dataset/episode_002.npz") as ep:
    positions = ep["observations"][steps, :3].copy()
    seed = int(ep["seed"])

# Recreate camera geometry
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

cam_pos = np.array(scene.camera[0].pos)
forward = np.array(scene.camera[0].forward)
forward /= np.linalg.norm(forward)

env.close()

# Actual camera-relative depths
actual_depths = (positions - cam_pos) @ forward

# Approximate depth from apparent scale.
# Calibrate using ONLY the first frame.
initial_depth = actual_depths[0]
initial_scale = scales[0]

estimated_depths = (
    initial_depth * initial_scale / scales
)

# Evaluate against simulator depth
errors = np.abs(estimated_depths - actual_depths)

correlation = np.corrcoef(
    1.0 / scales,
    actual_depths
)[0, 1]

print("\nWEEK 6 - SCALE VS DEPTH")
print("--------------------------------")
print("Positions evaluated:", len(steps))
print(f"Correlation (inverse scale vs depth): {correlation:.4f}")
print(f"Mean absolute depth error: {errors.mean():.4f} m")
print(f"Maximum absolute depth error: {errors.max():.4f} m")
print(f"Initial calibration scale: {initial_scale:.3f}")

# Plot estimated and actual depth
plt.figure(figsize=(9, 5))

plt.plot(
    steps,
    actual_depths,
    label="Actual depth"
)

plt.plot(
    steps,
    estimated_depths,
    linestyle="--",
    label="Scale-estimated depth"
)

plt.xlabel("Simulation Step")
plt.ylabel("Camera-relative depth (m)")
plt.title("Gripper Depth: Actual vs. Estimated from Scale")
plt.legend()
plt.grid(True)
plt.tight_layout()

output = folder / "scale_depth_comparison.png"
plt.savefig(output, dpi=160)
plt.close()

print("Saved graph:", output)
