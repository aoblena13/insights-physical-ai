
"""Build the final six-configuration Week 8 RMSE table."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from scripts.evaluation import evaluate_week8_benchmark_imu as base


ROOT = Path("results/week8/insights_vs_pristine")
OUTPUT = Path("results/week8/deliverable")
OUTPUT.mkdir(parents=True, exist_ok=True)

REFERENCE = Path("results/reference_frames")

MODEL_PATH = Path(
    "results/week8/sensor_sampling/models/video_only_model.pt"
)


# --------------------------------------------------
# EXTRACT PRISTINE RGB FEATURES
# --------------------------------------------------

print("\nExtracting pristine RGB features...", flush=True)

images = []

for step in range(1, 101):

    path = REFERENCE / f"frame_{step:03d}.png"

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Missing image: {path}")

    if image.shape != (480, 480, 3):
        raise RuntimeError(f"Unexpected image shape: {path}")

    images.append(image)


features = []

for start in range(0, len(images), 16):

    batch = []

    for image in images[start:start + 16]:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        batch.append(
            base.transform(Image.fromarray(rgb))
        )

    with torch.inference_mode():

        encoded = base.encoder(
            torch.stack(batch)
        ).numpy()

    features.append(encoded.astype(np.float32))


features = np.concatenate(features)

assert features.shape == (100, 512)

t = np.arange(3, 100)

pristine_temporal = np.concatenate(
    [
        features[t - 3],
        features[t - 2],
        features[t - 1],
        features[t]
    ],
    axis=1
)

assert pristine_temporal.shape == (97, 2048)


# --------------------------------------------------
# LOAD SAME VIDEO-ONLY MODEL USED FOR INSIGHTS
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model = base.ReconstructionModel(2048)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

with torch.inference_mode():

    predictions = model(
        torch.from_numpy(pristine_temporal)
    ).numpy()


target_mean = np.asarray(
    checkpoint["target_mean"],
    dtype=np.float32
)

target_std = np.asarray(
    checkpoint["target_std"],
    dtype=np.float32
)

predictions = (
    predictions * target_std
    + target_mean
)

predicted_position = predictions[:, :3]
predicted_velocity = predictions[:, 3:]

predicted_acceleration = (
    predicted_velocity[1:]
    - predicted_velocity[:-1]
) / 0.04


# --------------------------------------------------
# CALCULATE TRUE 3D VECTOR RMSE
# --------------------------------------------------

position_error = np.linalg.norm(
    predicted_position - base.true_position,
    axis=1
)

velocity_error = np.linalg.norm(
    predicted_velocity - base.true_velocity,
    axis=1
)

acceleration_error = np.linalg.norm(
    predicted_acceleration - base.true_acceleration,
    axis=1
)

pristine_result = {
    "configuration": "Pristine RGB",
    "position_rmse_cm": float(
        np.sqrt(np.mean(position_error ** 2)) * 100
    ),
    "velocity_rmse_mps": float(
        np.sqrt(np.mean(velocity_error ** 2))
    ),
    "acceleration_rmse_mps2": float(
        np.sqrt(np.mean(acceleration_error ** 2))
    ),
    "orientation_error": "Not measured"
}


# --------------------------------------------------
# LOAD THE FOUR VERIFIED INSIGHTS RESULTS
# --------------------------------------------------

insights = pd.read_csv(
    ROOT / "benchmark_four_model_rmse.csv"
)

assert len(insights) == 4

insights["configuration"] = insights[
    "configuration"
].replace({
    "INSIGHTS RGB (sensor-model baseline)":
        "INSIGHTS RGB"
})

expected = [
    "INSIGHTS RGB",
    "INSIGHTS RGB + Actions",
    "INSIGHTS RGB + IMU",
    "INSIGHTS RGB + Actions + IMU"
]

assert set(insights["configuration"]) == set(expected)

insights = insights.set_index(
    "configuration"
).loc[expected].reset_index()


# --------------------------------------------------
# ASSEMBLE SIX-CONFIGURATION TABLE
# --------------------------------------------------

perfect_state = {
    "configuration": "Perfect State",
    "position_rmse_cm": 0.0,
    "velocity_rmse_mps": 0.0,
    "acceleration_rmse_mps2": 0.0,
    "orientation_error": "Not measured"
}

columns = [
    "configuration",
    "position_rmse_cm",
    "velocity_rmse_mps",
    "acceleration_rmse_mps2",
    "orientation_error"
]

final = pd.concat(
    [
        pd.DataFrame([
            perfect_state,
            pristine_result
        ]),
        insights[columns]
    ],
    ignore_index=True
)

final = final[columns]

assert len(final) == 6

assert np.isfinite(
    final[
        [
            "position_rmse_cm",
            "velocity_rmse_mps",
            "acceleration_rmse_mps2"
        ]
    ].to_numpy(dtype=float)
).all()


# --------------------------------------------------
# SAVE AND PRINT
# --------------------------------------------------

destination = (
    OUTPUT / "week8_six_configuration_rmse.csv"
)

final.to_csv(
    destination,
    index=False
)

print("\nFINAL WEEK 8 - SIX CONFIGURATIONS")
print("-----------------------------------------")

print(
    final.round(4).to_string(index=False)
)

print("\nEvaluation details:")
print("- Perfect State is an ideal reference, not a measured model")
print("- Other rows use 97 matched benchmark sequences")
print("- Acceleration uses 96 adjacent prediction pairs")
print("- Orientation was not measured")
print("- Pristine and INSIGHTS RGB use the same model")
print("- Action/IMU models use the same training dataset family")

print("\nSaved:", destination)
print("SIX-CONFIGURATION COMPARISON COMPLETE")
