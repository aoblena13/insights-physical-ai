
"""Week 8 Experiment 7: evaluate sensor sampling rates."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt


ROOT = Path("results/week8/sensor_sampling")
VIDEO = ROOT / "video_features"
ALIGNED = ROOT / "aligned"
MODELS = ROOT / "models"

RATES = [100, 50, 25, 10, 5, 1]
DT = 0.04

torch.set_num_threads(min(4, torch.get_num_threads()))


# --------------------------------------------------
# MODEL ARCHITECTURE (SAME AS TRAINING)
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


def load_model(name):

    checkpoint = torch.load(
        MODELS / f"{name}_model.pt",
        map_location="cpu",
        weights_only=False
    )

    model = ReconstructionModel(
        int(checkpoint["input_size"])
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


# --------------------------------------------------
# LOAD SYNCHRONIZED TEST DATA
# --------------------------------------------------

with np.load(VIDEO / "test_temporal.npz") as data:

    video = data["features"].astype(np.float32)
    true_position = data["position"].astype(np.float32)
    true_velocity = data["velocity"].astype(np.float32)

    episodes = data["episode"].copy()
    steps = data["step"].copy()
    timestamps = data["timestamp"].copy()

assert video.shape == (957, 2048)
assert true_position.shape == (957, 3)
assert true_velocity.shape == (957, 3)

np.testing.assert_allclose(
    timestamps,
    steps / 25,
    atol=1e-6,
    rtol=0
)

# Only compare consecutive frames from the same episode.
valid = (
    (episodes[1:] == episodes[:-1]) &
    (steps[1:] == steps[:-1] + 1)
)

pairs = np.where(valid)[0]

true_acceleration = (
    true_velocity[pairs + 1] -
    true_velocity[pairs]
) / DT


# --------------------------------------------------
# LOAD BOTH MODELS
# --------------------------------------------------

video_model, video_ckpt = load_model("video_only")
imu_model, imu_ckpt = load_model("video_imu")

assert video_ckpt["input_size"] == 2048
assert imu_ckpt["input_size"] == 2139

np.testing.assert_allclose(
    video_ckpt["target_mean"],
    imu_ckpt["target_mean"]
)

np.testing.assert_allclose(
    video_ckpt["target_std"],
    imu_ckpt["target_std"]
)


# --------------------------------------------------
# NORMALIZE SENSOR INPUTS
# --------------------------------------------------

def normalize_sensor(raw):

    assert raw.shape == (957, 13, 7)

    mean = np.asarray(
        imu_ckpt["sensor_mean"],
        dtype=np.float32
    )

    std = np.asarray(
        imu_ckpt["sensor_std"],
        dtype=np.float32
    )

    age_scale = float(imu_ckpt["age_scale"])

    motion = (
        raw[..., :6] - mean
    ) / std

    motion = np.clip(motion, -10, 10)

    age = raw[..., 6:7] / age_scale

    combined = np.concatenate(
        [motion, age],
        axis=-1
    )

    return combined.reshape(
        len(raw), 91
    ).astype(np.float32)


# --------------------------------------------------
# PREDICT POSITION AND VELOCITY
# --------------------------------------------------

def predict(model, checkpoint, inputs):

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(inputs), 256):

            batch = torch.from_numpy(
                inputs[start:start + 256].astype(
                    np.float32
                )
            )

            predictions.append(
                model(batch).numpy()
            )

    output = np.concatenate(
        predictions,
        axis=0
    )

    return (
        output * checkpoint["target_std"]
        + checkpoint["target_mean"]
    )


# --------------------------------------------------
# CALCULATE RECONSTRUCTION ERRORS
# --------------------------------------------------

def calculate_metrics(prediction):

    estimated_position = prediction[:, :3]
    estimated_velocity = prediction[:, 3:]

    position_error = np.linalg.norm(
        estimated_position - true_position,
        axis=1
    ) * 100

    velocity_error = np.linalg.norm(
        estimated_velocity - true_velocity,
        axis=1
    )

    estimated_acceleration = (
        estimated_velocity[pairs + 1] -
        estimated_velocity[pairs]
    ) / DT

    acceleration_error = np.linalg.norm(
        estimated_acceleration - true_acceleration,
        axis=1
    )

    return {
        "position_cm": float(position_error.mean()),
        "position_p95_cm": float(
            np.percentile(position_error, 95)
        ),
        "velocity_mps": float(velocity_error.mean()),
        "acceleration_mps2": float(
            acceleration_error.mean()
        ),
        "failure_rate_pct": float(
            np.mean(position_error > 5) * 100
        )
    }


# --------------------------------------------------
# VIDEO-ONLY BASELINE
# --------------------------------------------------

results = []

video_prediction = predict(
    video_model,
    video_ckpt,
    video
)

baseline = calculate_metrics(video_prediction)

results.append({
    "model": "video_only",
    "sensor_hz": 0,
    **baseline
})

print("\nVIDEO-ONLY BASELINE")
print("-----------------------------")
print(
    f"Position: {baseline['position_cm']:.4f} cm"
)
print(
    f"Velocity: {baseline['velocity_mps']:.4f} m/s"
)
print(
    f"Acceleration: "
    f"{baseline['acceleration_mps2']:.4f} m/s^2"
)
print(
    f"Failure rate: "
    f"{baseline['failure_rate_pct']:.2f}%"
)


# --------------------------------------------------
# EVALUATE VIDEO + IMU AT ALL SIX RATES
# --------------------------------------------------

print("\nVIDEO + IMU RESULTS")
print("-----------------------------")

for rate in RATES:

    with np.load(
        ALIGNED / f"test_{rate}hz.npz"
    ) as data:

        np.testing.assert_array_equal(
            data["episode"],
            episodes
        )

        np.testing.assert_array_equal(
            data["step"],
            steps
        )

        raw_sensor = data["sensor"].astype(
            np.float32
        )

    sensor = normalize_sensor(raw_sensor)

    model_input = np.concatenate(
        [video, sensor],
        axis=1
    )

    assert model_input.shape == (957, 2139)

    prediction = predict(
        imu_model,
        imu_ckpt,
        model_input
    )

    metrics = calculate_metrics(prediction)

    results.append({
        "model": "video_imu",
        "sensor_hz": rate,
        **metrics
    })

    print(
        f"{rate:3d} Hz | "
        f"Position: {metrics['position_cm']:.4f} cm | "
        f"Velocity: {metrics['velocity_mps']:.4f} m/s | "
        f"Acceleration: "
        f"{metrics['acceleration_mps2']:.4f} m/s^2 | "
        f"Failures: {metrics['failure_rate_pct']:.2f}%"
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

df = pd.DataFrame(results)

df["position_improvement_pct"] = (
    (
        baseline["position_cm"] -
        df["position_cm"]
    ) / baseline["position_cm"] * 100
)

output = ROOT / "sensor_sampling_results.csv"

df.to_csv(output, index=False)

print("\nFINAL SENSOR SAMPLING RESULTS")
print("-----------------------------")
print(df.round(4).to_string(index=False))


# --------------------------------------------------
# CREATE COMPARISON GRAPHS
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

sensor_df = df[df["model"] == "video_imu"]
sensor_df = sensor_df.sort_values("sensor_hz")

for column, ylabel, filename in metrics:

    plt.figure(figsize=(7, 4))

    plt.plot(
        sensor_df["sensor_hz"],
        sensor_df[column],
        marker="o",
        label="Video + IMU"
    )

    plt.axhline(
        baseline[column],
        linestyle="--",
        label="Video only"
    )

    plt.xscale("log")
    plt.xticks(
        [1, 5, 10, 25, 50, 100],
        ["1", "5", "10", "25", "50", "100"]
    )

    plt.xlabel("Sensor sampling rate (Hz)")
    plt.ylabel(ylabel)
    plt.title(f"Sensor Sampling vs. {ylabel}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ROOT / f"sampling_vs_{filename}.png",
        dpi=150
    )

    plt.close()


print("\nEVALUATION COMPLETE")
print("Test sequences:", len(video))
print("Acceleration pairs:", len(pairs))
print("Saved:", output)
print("Saved four comparison graphs.")
