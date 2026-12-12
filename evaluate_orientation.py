import numpy as np
from scipy.spatial.transform import Rotation

from src.evaluation.metrics import orientation_error

# Load our recorded episode
data = np.load("results/week5/dataset/episode_002.npz")

# Actual block rotation (Euler angles in radians)
actual_angles = data["observations"][:, 11:14]

# Convert Euler angles to quaternions (w, x, y, z)
actual_quat = np.roll(
    Rotation.from_euler("xyz", actual_angles).as_quat(),
    1,
    axis=1
)

# Baseline: assume orientation stays at its initial value
estimated_quat = np.repeat(
    actual_quat[:1],
    len(actual_quat),
    axis=0
)

error = orientation_error(actual_quat, estimated_quat)

print(f"Fixed-orientation baseline error: {error:.4f} degrees")

# Calculate orientation error at every step
dot = np.sum(actual_quat * estimated_quat, axis=1)
dot = np.clip(np.abs(dot), 0, 1)

errors_deg = np.degrees(2 * np.arccos(dot))

print(f"Maximum orientation error: {np.max(errors_deg):.4f} degrees")
print(f"Step with largest error: {np.argmax(errors_deg)}")