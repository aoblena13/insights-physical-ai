
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

folder = Path("results/week6")

# Load aligned INSIGHTS tracking results
with open(folder / "insights_tracking_comparison.csv", newline="") as f:
    rows = list(csv.DictReader(f))

steps = np.array([int(r["step"]) for r in rows])
pixel_x = np.array([float(r["recorded_x"]) for r in rows])
pixel_y = np.array([float(r["recorded_y"]) for r in rows])

# Load actual gripper XYZ positions
with np.load("results/week5/dataset/episode_002.npz") as data:
    observations = data["observations"].copy()

gripper_xyz = observations[steps, 0:3]

# -------------------------
# Plot 1: Image-space path
# -------------------------
plt.figure(figsize=(7, 7))

plt.plot(pixel_x, pixel_y, marker=".", markersize=4)

plt.scatter(pixel_x[0], pixel_y[0], s=85, label="Start")
plt.scatter(pixel_x[-1], pixel_y[-1], s=85, label="End")

plt.xlabel("Pixel X")
plt.ylabel("Pixel Y")
plt.title("INSIGHTS Gripper Trajectory (2D)")
plt.xlim(0, 480)
plt.ylim(480, 0)
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(folder / "image_space_trajectory.png", dpi=160)
plt.close()

# -------------------------
# Plot 2: Ground-truth 3D path
# -------------------------
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    gripper_xyz[:, 0],
    gripper_xyz[:, 1],
    gripper_xyz[:, 2],
    marker=".",
    markersize=3
)

ax.scatter(*gripper_xyz[0], s=85, label="Start")
ax.scatter(*gripper_xyz[-1], s=85, label="End")

ax.set_xlabel("World X (m)")
ax.set_ylabel("World Y (m)")
ax.set_zlabel("World Z (m)")
ax.set_title("Ground-Truth Gripper Trajectory (3D)")
ax.legend()

plt.tight_layout()
plt.savefig(folder / "ground_truth_3d_trajectory.png", dpi=160)
plt.close()

print("\nWEEK 6 - DAY 3 TRAJECTORIES")
print("--------------------------------")
print("Aligned positions:", len(steps))
print("Unobserved steps:", sorted(set(range(71)) - set(steps)))
print("Saved image_space_trajectory.png")
print("Saved ground_truth_3d_trajectory.png")
