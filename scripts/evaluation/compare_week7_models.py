from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

root = Path("results/week7")

data = np.load(root / "test_temporal.npz")

features = data["features"].astype(np.float32)
true_position = data["position"]
true_velocity = data["velocity"]

assert features.shape == (957, 2048)


class Model(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)


def evaluate(filename, input_size):
    checkpoint = torch.load(
        root / filename,
        map_location="cpu",
        weights_only=False
    )

    model = Model(input_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Single frame: only features at time t
    # Temporal: features from t-3 through t
    x = features if input_size == 2048 else features[:, -512:]

    with torch.no_grad():
        predictions = model(
            torch.from_numpy(x)
        ).numpy()

    # Convert normalized outputs to physical units
    predictions = (
        predictions * checkpoint["target_std"]
        + checkpoint["target_mean"]
    )

    position_errors = np.linalg.norm(
        predictions[:, :3] - true_position,
        axis=1
    )

    velocity_errors = np.linalg.norm(
        predictions[:, 3:] - true_velocity,
        axis=1
    )

    return {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_sequences": len(x),
        "position_mean_cm": float(position_errors.mean() * 100),
        "position_p95_cm": float(np.percentile(position_errors, 95) * 100),
        "velocity_mean_mps": float(velocity_errors.mean()),
        "velocity_p95_mps": float(np.percentile(velocity_errors, 95))
    }


results = {
    "single_frame": evaluate(
        "best_week7_singleframe_model.pt", 512
    ),
    "four_frames": evaluate(
        "best_week7_temporal_model.pt", 2048
    )
}

print("\nFINAL HELD-OUT TEST RESULTS")
print("Test sequences: 957")

for name, metrics in results.items():
    print(f"\n{name.upper()}")
    print("Checkpoint epoch:", metrics["checkpoint_epoch"])
    print(f"Position mean error: {metrics['position_mean_cm']:.2f} cm")
    print(f"Position 95th percentile: {metrics['position_p95_cm']:.2f} cm")
    print(f"Velocity mean error: {metrics['velocity_mean_mps']:.3f} m/s")
    print(f"Velocity 95th percentile: {metrics['velocity_p95_mps']:.3f} m/s")

output = root / "week7_final_comparison.json"

with open(output, "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved:", output)