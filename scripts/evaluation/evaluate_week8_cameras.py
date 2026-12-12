
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8/camera_angle")
views = ["original", "front", "45_degree", "side", "overhead"]

class TemporalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)

results = []
reference = None

for view in views:
    data = np.load(root / "temporal" / f"{view}_test.npz")

    features = data["features"].astype(np.float32)
    position = data["position"]
    velocity = data["velocity"]
    episodes = data["episode"]
    steps = data["step"]

    assert features.shape == (957, 2048)

    # Verify exactly matching ground truth and test moments
    if reference is None:
        reference = {
            k: data[k].copy()
            for k in ["position", "velocity", "episode", "step"]
        }
    else:
        for key, original in reference.items():
            np.testing.assert_array_equal(data[key], original)

    checkpoint = torch.load(
        root / "models" / f"{view}_model.pt",
        map_location="cpu",
        weights_only=False
    )

    model = TemporalMLP()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features)
        ).numpy()

    prediction = (
        prediction * checkpoint["target_std"]
        + checkpoint["target_mean"]
    )

    pred_position = prediction[:, :3]
    pred_velocity = prediction[:, 3:]

    # Average 3D errors
    position_error = np.linalg.norm(
        pred_position - position, axis=1
    ).mean() * 100

    velocity_error = np.linalg.norm(
        pred_velocity - velocity, axis=1
    ).mean()

    # Per-axis position errors
    axis_errors = np.abs(
        pred_position - position
    ).mean(axis=0) * 100

    # Acceleration from consecutive velocity predictions
    valid = (
        (episodes[1:] == episodes[:-1]) &
        (steps[1:] - steps[:-1] == 1)
    )

    ids = np.where(valid)[0]
    dt = 0.04

    pred_acc = (
        pred_velocity[ids + 1] - pred_velocity[ids]
    ) / dt

    true_acc = (
        velocity[ids + 1] - velocity[ids]
    ) / dt

    acceleration_error = np.linalg.norm(
        pred_acc - true_acc, axis=1
    ).mean()

    results.append({
        "camera": view,
        "position_cm": position_error,
        "velocity_mps": velocity_error,
        "acceleration_mps2": acceleration_error,
        "x_error_cm": axis_errors[0],
        "y_error_cm": axis_errors[1],
        "z_error_cm": axis_errors[2]
    })

df = pd.DataFrame(results)

print("\nWEEK 8 - CAMERA ANGLE TEST RESULTS")
print(df.round(4).to_string(index=False))

df.to_csv(
    root / "camera_test_results.csv",
    index=False
)

# Save comparison graphs
for column, ylabel, filename in [
    ("position_cm", "Position error (cm)", "position"),
    ("velocity_mps", "Velocity error (m/s)", "velocity"),
    ("acceleration_mps2", "Acceleration error (m/s²)", "acceleration")
]:
    plt.figure(figsize=(8, 4))
    plt.bar(df["camera"], df[column])
    plt.ylabel(ylabel)
    plt.title(f"Camera Angle vs. {filename.capitalize()} Error")
    plt.tight_layout()
    plt.savefig(
        root / f"camera_vs_{filename}_error.png",
        dpi=150
    )
    plt.close()

print("\nCross-camera test alignment: PASSED")
print("Test sequences:", len(steps))
print("Acceleration pairs:", len(ids))
print("Saved results and three graphs.")
