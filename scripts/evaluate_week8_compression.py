
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

root = Path("results/week8")
folder = root / "compression"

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

# Original PNG features are our reference condition
reference = np.load(root / "test_25fps.npz")

conditions = [("Original PNG", None)]
conditions += [(f"CRF {crf}", crf)
               for crf in [18, 24, 30, 36, 42]]

results = []

for name, crf in conditions:

    if crf is None:
        data = reference
    else:
        data = np.load(folder / f"features_crf{crf}.npz")

    features = data["features"].astype(np.float32)
    position = data["position"]
    velocity = data["velocity"]
    episodes = data["episode"]
    steps = data["step"]

    # Make sure every condition uses identical test examples
    assert features.shape == (162, 2048)
    for key in ["position", "velocity", "episode", "step"]:
        assert np.array_equal(data[key], reference[key]), (
            f"{name}: alignment failed for {key}"
        )

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features)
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

    # Acceleration calculated only within each episode
    valid = (
        (episodes[1:] == episodes[:-1]) &
        (steps[1:] > steps[:-1])
    )
    ids = np.where(valid)[0]

    dt = (steps[ids + 1] - steps[ids]) * 0.04

    pred_acc = (
        pred_velocity[ids + 1] - pred_velocity[ids]
    ) / dt[:, None]

    true_acc = (
        velocity[ids + 1] - velocity[ids]
    ) / dt[:, None]

    acceleration_error = np.linalg.norm(
        pred_acc - true_acc, axis=1
    ).mean()

    if crf is None:
        size_mb = None
    else:
        size_mb = sum(
            p.stat().st_size
            for p in folder.glob(f"episode_*_crf{crf}.mp4")
        ) / (1024 ** 2)

    results.append({
        "condition": name,
        "crf": crf,
        "video_size_mb": size_mb,
        "position_error_cm": position_error,
        "velocity_error_mps": velocity_error,
        "acceleration_error_mps2": acceleration_error
    })

df = pd.DataFrame(results)

print("\nWEEK 8 - COMPRESSION EXPERIMENT RESULTS")
print(df.round(4).to_string(index=False))

df.to_csv(folder / "compression_results.csv", index=False)

# Plot compressed conditions against original PNG baseline
metrics = [
    ("position_error_cm", "Position error (cm)", "position"),
    ("velocity_error_mps", "Velocity error (m/s)", "velocity"),
    ("acceleration_error_mps2", "Acceleration error (m/s²)", "acceleration")
]

for column, ylabel, name in metrics:
    plt.figure(figsize=(7, 4))

    compressed = df[df["crf"].notna()]
    baseline = df.iloc[0][column]

    plt.plot(
        compressed["crf"],
        compressed[column],
        "o-",
        label="H.264 compressed"
    )

    plt.axhline(
        baseline,
        linestyle="--",
        label="Original PNG baseline"
    )

    plt.xlabel("Compression level (CRF)")
    plt.ylabel(ylabel)
    plt.title(f"Compression vs. {name.capitalize()} Error")
    plt.xticks([18, 24, 30, 36, 42])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        folder / f"compression_vs_{name}_error.png",
        dpi=150
    )
    plt.close()

print("\nSaved compression_results.csv")
print("Saved three compression comparison graphs.")
