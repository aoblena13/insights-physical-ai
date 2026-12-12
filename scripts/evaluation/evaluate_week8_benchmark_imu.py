
"""Evaluate RGB-only and RGB+IMU on the Week 8 INSIGHTS benchmark."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights


ROOT = Path("results/week8/insights_vs_pristine")
MODELS = Path("results/week8/sensor_sampling/models")
VIDEO = Path("results/insights_benchmark_v2.mp4")
DT = 0.04

torch.set_num_threads(min(4, torch.get_num_threads()))


# --------------------------------------------------
# LOAD AND VERIFY ALIGNED DATA
# --------------------------------------------------

truth = pd.read_csv(
    ROOT / "benchmark_ground_truth.csv"
).sort_values("step")

mapping = pd.read_csv(
    ROOT / "v2_candidate_alignment.csv"
)

mapping = (
    mapping.sort_values("matching_mae")
    .drop_duplicates("matched_step")
    .sort_values("matched_step")
)

np.testing.assert_array_equal(
    truth["step"].to_numpy(),
    np.arange(1, 101)
)

np.testing.assert_array_equal(
    mapping["matched_step"].to_numpy(),
    np.arange(1, 101)
)

xyz = truth[["x", "y", "z"]].to_numpy(
    dtype=np.float32
)

with np.load(
    ROOT / "benchmark_imu_windows_100hz.npz"
) as data:

    sensor_windows = data["sensor"].astype(np.float32)
    sensor_steps = data["step"].copy()

np.testing.assert_array_equal(
    sensor_steps,
    np.arange(4, 101)
)

assert sensor_windows.shape == (97, 13, 7)

print("Ground truth: PASSED")
print("Image alignment: PASSED")
print("IMU alignment: PASSED")


# --------------------------------------------------
# EXTRACT INSIGHTS IMAGE FEATURES
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

frame_indices = mapping["video_frame"].to_numpy()
images = []

try:

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        ok, frame = cap.read()

        if not ok:
            raise RuntimeError(
                f"Cannot read frame {frame_index}"
            )

        image = cv2.resize(
            frame[20:678, 0:1152],
            (480, 480),
            interpolation=cv2.INTER_AREA
        )

        images.append(image)

finally:
    cap.release()

weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()

features = []

print("Extracting RGB features...", flush=True)

for start in range(0, len(images), 16):

    batch = []

    for image in images[start:start + 16]:

        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        batch.append(
            transform(Image.fromarray(rgb))
        )

    with torch.inference_mode():

        output = encoder(
            torch.stack(batch)
        ).numpy()

    features.append(output.astype(np.float32))

features = np.concatenate(features)

assert features.shape == (100, 512)

t = np.arange(3, 100)

video_features = np.concatenate(
    [
        features[t - 3],
        features[t - 2],
        features[t - 1],
        features[t]
    ],
    axis=1
)

assert video_features.shape == (97, 2048)


# --------------------------------------------------
# PREPARE TRUE TRAJECTORY
# --------------------------------------------------

true_position = xyz[t]

true_velocity = (
    xyz[t] - xyz[t - 1]
) / DT

true_acceleration = (
    true_velocity[1:]
    - true_velocity[:-1]
) / DT


# --------------------------------------------------
# DEFINE TRAINED MODEL ARCHITECTURE
# --------------------------------------------------

class ReconstructionModel(nn.Module):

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


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate(name, use_imu):

    path = MODELS / f"{name}_model.pt"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    input_size = checkpoint["input_size"]

    model = ReconstructionModel(input_size)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    if use_imu:

        sensor_mean = np.asarray(
            checkpoint["sensor_mean"],
            dtype=np.float32
        )

        sensor_std = np.asarray(
            checkpoint["sensor_std"],
            dtype=np.float32
        )

        age_scale = float(
            checkpoint["age_scale"]
        )

        motion = (
            sensor_windows[:, :, :6]
            - sensor_mean
        ) / sensor_std

        motion = np.clip(
            motion, -10, 10
        )

        age = (
            sensor_windows[:, :, 6:7]
            / age_scale
        )

        normalized_sensor = np.concatenate(
            [motion, age],
            axis=2
        ).reshape(97, 91)

        inputs = np.concatenate(
            [video_features, normalized_sensor],
            axis=1
        )

    else:

        inputs = video_features

    inputs = inputs.astype(np.float32)

    assert inputs.shape == (97, input_size)

    with torch.inference_mode():

        predictions = model(
            torch.from_numpy(inputs)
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
    ) / DT

    position_error = np.linalg.norm(
        predicted_position - true_position,
        axis=1
    )

    velocity_error = np.linalg.norm(
        predicted_velocity - true_velocity,
        axis=1
    )

    acceleration_error = np.linalg.norm(
        predicted_acceleration - true_acceleration,
        axis=1
    )

    return {
        "configuration": (
            "INSIGHTS RGB + IMU"
            if use_imu
            else "INSIGHTS RGB (sensor-model baseline)"
        ),
        "position_rmse_cm": float(
            np.sqrt(np.mean(position_error ** 2)) * 100
        ),
        "velocity_rmse_mps": float(
            np.sqrt(np.mean(velocity_error ** 2))
        ),
        "acceleration_rmse_mps2": float(
            np.sqrt(np.mean(acceleration_error ** 2))
        ),
        "orientation_error": "Not measured",
        "position_samples": 97,
        "acceleration_samples": 96
    }


# --------------------------------------------------
# RUN BOTH MODELS
# --------------------------------------------------

results = [
    evaluate("video_only", use_imu=False),
    evaluate("video_imu", use_imu=True)
]

summary = pd.DataFrame(results)

output = ROOT / "benchmark_imu_model_rmse.csv"

summary.to_csv(output, index=False)

print("\nWEEK 8 BENCHMARK - RGB VS RGB + IMU")
print("----------------------------------------")
print(summary.round(4).to_string(index=False))

print("\nEvaluation complete.")
print("Saved:", output)
