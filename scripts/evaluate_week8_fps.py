from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8")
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

target_mean = np.asarray(checkpoint["target_mean"])
target_std = np.asarray(checkpoint["target_std"])

fps_values = [25, 20, 15, 10, 5]
results = []

reference_episodes = None
reference_steps = None

for fps in fps_values:
    data = np.load(root / f"test_{fps}fps.npz")

    features = data["features"]
    true_position = data["position"]
    true_velocity = data["velocity"]
    episodes = data["episode"]
    steps = data["step"]

    # Verify identical evaluation moments across FPS conditions
    if reference_episodes is None:
        reference_episodes = episodes.copy()
        reference_steps = steps.copy()
    else:
        assert np.array_equal(episodes, reference_episodes)
        assert np.array_equal(steps, reference_steps)

    assert np.array_equal(data["source_steps"][:, -1], steps)

    # Predict physical state
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(features.astype(np.float32))
        ).numpy()

    prediction = prediction * target_std + target_mean

    predicted_position = prediction[:, :3]
    predicted_velocity = prediction[:, 3:]

    # Position error
    position_error = np.linalg.norm(
        predicted_position - true_position,
        axis=1
    )

    # Velocity error
    velocity_error = np.linalg.norm(
        predicted_velocity - true_velocity,
        axis=1
    )

    # Acceleration from change in velocity.
    # Never connect two different episodes.
    valid = (
        (episodes[1:] == episodes[:-1]) &
        (steps[1:] > steps[:-1])
    )

    ids = np.where(valid)[0]

    dt = (
        steps[ids + 1] - steps[ids]
    ) * 0.04

    predicted_acceleration = (
        predicted_velocity[ids + 1] -
        predicted_velocity[ids]
    ) / dt[:, None]

    true_acceleration = (
        true_velocity[ids + 1] -
        true_velocity[ids]
    ) / dt[:, None]

    acceleration_error = np.linalg.norm(
        predicted_acceleration - true_acceleration,
        axis=1
    )

    results.append({
        "fps": fps,
        "position_error_cm": position_error.mean() * 100,
        "velocity_error_mps": velocity_error.mean(),
        "acceleration_error_mps2": acceleration_error.mean(),
        "samples": len(position_error),
        "acceleration_pairs": len(acceleration_error)
    })

df = pd.DataFrame(results).sort_values("fps")

print("\nWEEK 8 - FPS EXPERIMENT RESULTS")
print(df.round(4).to_string(index=False))

output = root / "fps_results.csv"
df.to_csv(output, index=False)

# Generate three graphs
metrics = [
    ("position_error_cm", "Position error (cm)", "position"),
    ("velocity_error_mps", "Velocity error (m/s)", "velocity"),
    ("acceleration_error_mps2", "Acceleration error (m/s²)", "acceleration")
]

for column, ylabel, name in metrics:
    plt.figure(figsize=(7, 4))
    plt.plot(df["fps"], df[column], "o-")
    plt.xlabel("Frame rate (FPS)")
    plt.ylabel(ylabel)
    plt.title(f"FPS vs. {name.capitalize()} Error")
    plt.xticks([5, 10, 15, 20, 25])
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(root / f"fps_vs_{name}_error.png", dpi=150)
    plt.close()

print("\nSaved:", output)
print("Saved three FPS comparison graphs.")