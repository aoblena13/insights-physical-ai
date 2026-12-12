from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8/resolution")
checkpoint_path = Path("results/week7/best_week7_temporal_model.pt")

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


checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

model = TemporalMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mean = np.asarray(checkpoint["target_mean"])
std = np.asarray(checkpoint["target_std"])

resolutions = [480, 320, 224, 160, 112, 80]
results = []

reference = None

for resolution in resolutions:

    data = np.load(root / f"test_{resolution}px.npz")

    features = data["features"].astype(np.float32)
    position = data["position"]
    velocity = data["velocity"]
    episodes = data["episode"]
    steps = data["step"]

    assert features.shape == (162, 2048)

    # Verify identical evaluation examples
    if reference is None:
        reference = {
            "episodes": episodes.copy(),
            "steps": steps.copy(),
            "position": position.copy(),
            "velocity": velocity.copy()
        }
    else:
        for key, values in [
            ("episodes", episodes),
            ("steps", steps),
            ("position", position),
            ("velocity", velocity)
        ]:
            assert np.array_equal(values, reference[key]), (
                f"Mismatch at {resolution}px: {key}"
            )

    # Predict position and velocity
    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features)
        ).numpy()

    prediction = prediction * std + mean

    pred_position = prediction[:, :3]
    pred_velocity = prediction[:, 3:]

    # Position error
    position_error = np.linalg.norm(
        pred_position - position,
        axis=1
    ).mean() * 100

    # Velocity error
    velocity_error = np.linalg.norm(
        pred_velocity - velocity,
        axis=1
    ).mean()

    # Acceleration from velocity changes
    # Only compare moments within the same episode
    valid = (
        (episodes[1:] == episodes[:-1]) &
        (steps[1:] > steps[:-1])
    )

    ids = np.where(valid)[0]

    dt = (
        steps[ids + 1] - steps[ids]
    ) * 0.04

    pred_acceleration = (
        pred_velocity[ids + 1] -
        pred_velocity[ids]
    ) / dt[:, None]

    true_acceleration = (
        velocity[ids + 1] -
        velocity[ids]
    ) / dt[:, None]

    acceleration_error = np.linalg.norm(
        pred_acceleration - true_acceleration,
        axis=1
    ).mean()

    results.append({
        "resolution": resolution,
        "pixels": resolution ** 2,
        "position_error_cm": position_error,
        "velocity_error_mps": velocity_error,
        "acceleration_error_mps2": acceleration_error
    })

df = pd.DataFrame(results).sort_values("resolution")

print("\nWEEK 8 - RESOLUTION EXPERIMENT RESULTS")
print(df.round(4).to_string(index=False))

df.to_csv(root / "resolution_results.csv", index=False)

# Generate graphs
metrics = [
    ("position_error_cm", "Position error (cm)", "position"),
    ("velocity_error_mps", "Velocity error (m/s)", "velocity"),
    ("acceleration_error_mps2", "Acceleration error (m/s²)", "acceleration")
]

for column, ylabel, name in metrics:

    plt.figure(figsize=(7, 4))

    plt.plot(
        df["resolution"],
        df[column],
        "o-"
    )

    plt.xlabel("Image resolution (width × height)")
    plt.ylabel(ylabel)
    plt.title(f"Resolution vs. {name.capitalize()} Error")
    plt.xticks(
        [80, 112, 160, 224, 320, 480],
        ["80²", "112²", "160²", "224²", "320²", "480²"]
    )
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        root / f"resolution_vs_{name}_error.png",
        dpi=150
    )
    plt.close()

print("\nSaved resolution_results.csv")
print("Saved three resolution comparison graphs.")