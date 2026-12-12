
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8")
folder = root / "missing_frames"

baseline = np.load(root / "test_25fps.npz")

# Load the same temporal model used in Experiments 1-3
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
    "results/week7/best_week7_temporal_model.pt",
    map_location="cpu",
    weights_only=False
)

model = TemporalMLP()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

mean = checkpoint["target_mean"]
std = checkpoint["target_std"]

episodes = baseline["episode"]
steps = baseline["step"]
position = baseline["position"]
velocity = baseline["velocity"]

# Valid pairs for estimating acceleration
valid = (
    (episodes[1:] == episodes[:-1]) &
    (steps[1:] > steps[:-1])
)
ids = np.where(valid)[0]
dt = (steps[ids + 1] - steps[ids]) * 0.04

true_acceleration = (
    velocity[ids + 1] - velocity[ids]
) / dt[:, None]


def evaluate(features):
    assert features.shape == (162, 2048)

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features.astype(np.float32))
        ).numpy()

    prediction = prediction * std + mean

    pred_position = prediction[:, :3]
    pred_velocity = prediction[:, 3:]

    position_error = np.linalg.norm(
        pred_position - position, axis=1
    ).mean() * 100

    velocity_error = np.linalg.norm(
        pred_velocity - velocity, axis=1
    ).mean()

    pred_acceleration = (
        pred_velocity[ids + 1] - pred_velocity[ids]
    ) / dt[:, None]

    acceleration_error = np.linalg.norm(
        pred_acceleration - true_acceleration,
        axis=1
    ).mean()

    return position_error, velocity_error, acceleration_error


# Original data without missing frames
base = evaluate(baseline["features"])

print("\nORIGINAL BASELINE (0% LOSS)")
print(f"Position:     {base[0]:.4f} cm")
print(f"Velocity:     {base[1]:.4f} m/s")
print(f"Acceleration: {base[2]:.4f} m/s^2")

results = []

for rate in [1, 5, 10, 20]:
    for mode in ["random", "bursty"]:
        for trial in range(1, 6):

            path = folder / (
                f"{mode}_{rate}pct_trial{trial}.npz"
            )

            data = np.load(path)

            # Verify matching evaluation samples
            for key in ["position", "velocity", "episode", "step"]:
                np.testing.assert_array_equal(
                    data[key], baseline[key]
                )

            errors = evaluate(data["features"])

            dropped = set(zip(
                data["drop_episode"].astype(str),
                data["drop_step"].astype(int)
            ))

            # Count four-frame inputs containing missing frames
            affected = sum(
                any(
                    (str(ep), int(s)) in dropped
                    for s in frame_steps
                )
                for ep, frame_steps in zip(
                    episodes, baseline["source_steps"]
                )
            )

            results.append({
                "loss_pct": rate,
                "mode": mode,
                "trial": trial,
                "affected_sequences": affected,
                "position_cm": errors[0],
                "velocity_mps": errors[1],
                "acceleration_mps2": errors[2]
            })

df = pd.DataFrame(results)
df.to_csv(folder / "missing_frame_trials.csv", index=False)

# Mean and standard deviation over 5 trials
summary = df.groupby(
    ["loss_pct", "mode"], as_index=False
).agg(
    affected_mean=("affected_sequences", "mean"),
    position_cm=("position_cm", "mean"),
    position_std=("position_cm", "std"),
    velocity_mps=("velocity_mps", "mean"),
    velocity_std=("velocity_mps", "std"),
    acceleration_mps2=("acceleration_mps2", "mean"),
    acceleration_std=("acceleration_mps2", "std")
)

print("\nMISSING FRAME EXPERIMENT RESULTS")
print(summary.round(4).to_string(index=False))

summary.to_csv(
    folder / "missing_frame_results.csv",
    index=False
)

# Graph each error metric
metrics = [
    ("position_cm", "position_std", "Position error (cm)", "position", base[0]),
    ("velocity_mps", "velocity_std", "Velocity error (m/s)", "velocity", base[1]),
    ("acceleration_mps2", "acceleration_std", "Acceleration error (m/s^2)", "acceleration", base[2])
]

for column, sd_column, ylabel, name, baseline_value in metrics:
    plt.figure(figsize=(7, 4))

    for mode in ["random", "bursty"]:
        subset = summary[summary["mode"] == mode]

        plt.errorbar(
            subset["loss_pct"],
            subset[column],
            yerr=subset[sd_column],
            marker="o",
            capsize=3,
            label=mode.capitalize()
        )

    plt.axhline(
        baseline_value,
        linestyle="--",
        label="0% loss baseline"
    )

    plt.xlabel("Missing frames (%)")
    plt.ylabel(ylabel)
    plt.title(f"Missing Frames vs. {name.capitalize()} Error")
    plt.xticks([1, 5, 10, 20])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        folder / f"missing_frames_vs_{name}.png",
        dpi=150
    )
    plt.close()

print("\nSaved trial results, summary, and three graphs.")
