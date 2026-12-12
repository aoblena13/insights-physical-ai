
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

OUTPUT = Path("results/week7")
SPLIT = "validation"

# ==========================================
# 1. LOAD SAVED FEATURES AND LABELS
# ==========================================

with np.load(OUTPUT / "validation_features.npz") as data:
    features = torch.tensor(
        data["features"], dtype=torch.float32
    )
    actual_xyz = data["xyz"].copy()

# Load the CSV records that identify each image
summary = pd.read_csv(
    OUTPUT / "dataset_image_summary.csv"
)

label_files = summary.loc[
    summary["split"] == SPLIT, "label_csv"
]

records = pd.concat(
    [pd.read_csv(path) for path in label_files],
    ignore_index=True
)

# Verify that the image records match cached labels
csv_xyz = records[["x", "y", "z"]].to_numpy()

assert len(records) == len(features)
assert np.allclose(csv_xyz, actual_xyz, atol=1e-6)
print("Image-label alignment check: PASSED")

# ==========================================
# 2. LOAD OUR TRAINED MODEL
# ==========================================

model = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Linear(128, 3)
)

checkpoint = torch.load(
    OUTPUT / "best_week7_model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# ==========================================
# 3. MAKE PREDICTIONS
# ==========================================

with torch.inference_mode():
    predicted_xyz = model(features).numpy()

# Calculate 3D distance error for each image
errors = np.linalg.norm(
    predicted_xyz - actual_xyz,
    axis=1
)

records["predicted_x"] = predicted_xyz[:, 0]
records["predicted_y"] = predicted_xyz[:, 1]
records["predicted_z"] = predicted_xyz[:, 2]
records["error_m"] = errors

# ==========================================
# 4. FIND BEST AND WORST PREDICTIONS
# ==========================================

ranked = records.sort_values("error_m")

best = ranked.head(10)
worst = ranked.tail(10).sort_values(
    "error_m", ascending=False
)

best.to_csv(
    OUTPUT / "validation_best_10.csv",
    index=False
)

worst.to_csv(
    OUTPUT / "validation_worst_10.csv",
    index=False
)

print("\nAVERAGE VALIDATION ERROR")
print(f"{errors.mean() * 100:.2f} cm")

for title, results in [
    ("10 BEST PREDICTIONS", best),
    ("10 WORST PREDICTIONS", worst)
]:
    print("\n" + title)
    print("-" * 50)

    for _, row in results.iterrows():
        print(
            f"{row['episode']} | "
            f"Step {int(row['step']):03d} | "
            f"Error {row['error_m'] * 100:.2f} cm"
        )

print("\nSaved both ranking files.")

# Compare average error across validation episodes
episode_errors = records.groupby("episode")["error_m"].mean()

print("\nAVERAGE ERROR BY EPISODE (CM)")
print((episode_errors.sort_values(ascending=False) * 100).round(2))

# Examine errors throughout episode 075
e = records[records["episode"] == "episode_075"].copy()

e["step_group"] = (e["step"] // 10) * 10

print("\nEPISODE 075 - ERROR BY STEP GROUP (CM)")

print(
    (e.groupby("step_group")["error_m"].mean() * 100)
    .round(2)
)

# Group predictions by actual gripper height
records["height_group"] = pd.qcut(
    records["z"],
    q=4,
    duplicates="drop"
)

print("\nERROR BY GRIPPER HEIGHT")
print(
    records.groupby("height_group", observed=True)
    .agg(
        examples=("error_m", "size"),
        mean_error_m=("error_m", "mean")
    )
    .assign(
        mean_error_cm=lambda d: d["mean_error_m"] * 100
    )[["examples", "mean_error_cm"]]
    .round(2)
)

for axis in ["x", "y"]:
    records[f"{axis}_group"] = pd.qcut(
        records[axis],
        q=4,
        duplicates="drop"
    )

    errors = (
        records.groupby(f"{axis}_group", observed=True)["error_m"]
        .mean() * 100
    )

    print(f"\nERROR BY {axis.upper()} POSITION (CM)")
    print(errors.round(2))

e = records[records["episode"] == "episode_075"]

print("\nEPISODE 075 - PREDICTION BIAS")

for axis in ["x", "y", "z"]:
    difference = (
        e[f"predicted_{axis}"] - e[axis]
    ) * 100

    print(
        axis.upper(),
        "| Mean signed error:",
        round(difference.mean(), 2),
        "cm"
    )