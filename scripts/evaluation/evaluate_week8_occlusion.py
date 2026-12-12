
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8")
folder = root / "occlusion"

# --------------------------------------------------
# LOAD TRAINED 45-DEGREE CAMERA MODEL
# --------------------------------------------------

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
    root / "camera_angle/models/45_degree_model.pt",
    map_location="cpu",
    weights_only=False
)

model = TemporalMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mean = checkpoint["target_mean"]
std = checkpoint["target_std"]

# --------------------------------------------------
# CLEAN BASELINE
# --------------------------------------------------

baseline = np.load(
    root / "camera_angle/temporal/45_degree_test.npz"
)

episodes = baseline["episode"]
steps = baseline["step"]
true_position = baseline["position"]
true_velocity = baseline["velocity"]

assert len(steps) == 957

# Only calculate acceleration between consecutive
# steps within the same episode.
valid = (
    (episodes[1:] == episodes[:-1]) &
    (steps[1:] - steps[:-1] == 1)
)

ids = np.where(valid)[0]
dt = 0.04

true_acceleration = (
    true_velocity[ids + 1] -
    true_velocity[ids]
) / dt


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(features):

    assert features.shape == (957, 2048)

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(
                features.astype(np.float32)
            )
        ).numpy()

    prediction = prediction * std + mean

    pred_position = prediction[:, :3]
    pred_velocity = prediction[:, 3:]

    # Position
    position_errors = np.linalg.norm(
        pred_position - true_position,
        axis=1
    ) * 100

    # Velocity
    velocity_errors = np.linalg.norm(
        pred_velocity - true_velocity,
        axis=1
    )

    # Acceleration
    pred_acceleration = (
        pred_velocity[ids + 1] -
        pred_velocity[ids]
    ) / dt

    acceleration_errors = np.linalg.norm(
        pred_acceleration - true_acceleration,
        axis=1
    )

    # Failure: position error greater than 5 cm
    failures = position_errors > 5.0

    return {
        "position_cm": float(position_errors.mean()),
        "position_p95_cm": float(
            np.percentile(position_errors, 95)
        ),
        "velocity_mps": float(velocity_errors.mean()),
        "acceleration_mps2": float(
            acceleration_errors.mean()
        ),
        "failure_rate_pct": float(
            failures.mean() * 100
        )
    }


# --------------------------------------------------
# EVALUATE CLEAN AND OCCLUDED CONDITIONS
# --------------------------------------------------

results = []

clean = evaluate(baseline["features"])

results.append({
    "target": "clean",
    "occlusion_pct": 0,
    **clean
})

print("\nCLEAN BASELINE")
print(
    f"Position: {clean['position_cm']:.3f} cm | "
    f"Velocity: {clean['velocity_mps']:.3f} m/s | "
    f"Acceleration: {clean['acceleration_mps2']:.3f} m/s^2 | "
    f"Failure rate: {clean['failure_rate_pct']:.2f}%"
)

for target in ["gripper", "block"]:
    for level in [25, 50, 75, 100]:

        data = np.load(
            folder / "features" /
            f"{target}_{level}.npz"
        )

        # Verify identical test moments and labels
        for key in [
            "position", "velocity", "episode", "step"
        ]:
            np.testing.assert_array_equal(
                data[key],
                baseline[key]
            )

        metrics = evaluate(data["features"])

        results.append({
            "target": target,
            "occlusion_pct": level,
            **metrics
        })

        print(
            f"{target:8s} | {level:3d}% | "
            f"Position: {metrics['position_cm']:.3f} cm | "
            f"Velocity: {metrics['velocity_mps']:.3f} m/s | "
            f"Failure rate: "
            f"{metrics['failure_rate_pct']:.2f}%"
        )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(results)

print("\nWEEK 8 - OCCLUSION EXPERIMENT RESULTS")
print(df.round(4).to_string(index=False))

df.to_csv(
    folder / "occlusion_results.csv",
    index=False
)


# --------------------------------------------------
# CREATE GRAPHS
# --------------------------------------------------

metrics = [
    ("position_cm", "Position error (cm)", "position"),
    ("velocity_mps", "Velocity error (m/s)", "velocity"),
    (
        "acceleration_mps2",
        "Acceleration error (m/s^2)",
        "acceleration"
    ),
    (
        "failure_rate_pct",
        "Predictions with >5 cm error (%)",
        "failure_rate"
    )
]

for column, ylabel, name in metrics:

    plt.figure(figsize=(7, 4))

    for target in ["gripper", "block"]:

        subset = df[
            df["target"] == target
        ].sort_values("occlusion_pct")

        # Include the clean baseline at 0%
        x = np.concatenate([
            [0],
            subset["occlusion_pct"].to_numpy()
        ])

        y = np.concatenate([
            [clean[column]],
            subset[column].to_numpy()
        ])

        plt.plot(
            x, y,
            marker="o",
            label=target.capitalize()
        )

    plt.xlabel("Occlusion level (% of target bounding box)")
    plt.ylabel(ylabel)
    plt.title(f"Occlusion vs. {name.replace('_', ' ').title()}")
    plt.xticks([0, 25, 50, 75, 100])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        folder / f"occlusion_vs_{name}.png",
        dpi=150
    )

    plt.close()


print("\nEvaluation complete.")
print("Test sequences:", len(steps))
print("Acceleration pairs:", len(ids))
print("Saved:", folder / "occlusion_results.csv")
print("Saved four comparison graphs.")
