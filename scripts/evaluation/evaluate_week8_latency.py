
"""Week 8 Experiment 9: telemetry latency."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

ROOT = Path("results/week8/sensor_sampling")
OUT = Path("results/week8/latency")
OUT.mkdir(parents=True, exist_ok=True)

DELAYS_MS = [0, 5, 10, 25, 50, 100]
RATE = 50
DT = 0.04

CHANNELS = [
    "ax", "ay", "az", "gx", "gy", "gz"
]

torch.set_num_threads(
    min(4, torch.get_num_threads())
)


# --------------------------------------------------
# MODEL ARCHITECTURE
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
        ROOT / "models" / f"{name}_model.pt",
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


video_model, video_ckpt = load_model(
    "video_only"
)

imu_model, imu_ckpt = load_model(
    "video_imu"
)


# --------------------------------------------------
# LOAD MATCHED TEST DATA
# --------------------------------------------------

with np.load(
    ROOT / "video_features/test_temporal.npz"
) as data:

    video = data["features"].astype(np.float32)
    true_position = data["position"].astype(np.float32)
    true_velocity = data["velocity"].astype(np.float32)

    episodes = data["episode"].copy()
    steps = data["step"].copy()

assert video.shape == (957, 2048)

valid = (
    (episodes[1:] == episodes[:-1])
    & (steps[1:] == steps[:-1] + 1)
)

pairs = np.where(valid)[0]

true_acceleration = (
    true_velocity[pairs + 1]
    - true_velocity[pairs]
) / DT


# --------------------------------------------------
# LOAD ORIGINAL 50 HZ SENSOR MEASUREMENTS
# --------------------------------------------------

sensor_data = {}

for episode in np.unique(episodes):

    frame = pd.read_csv(
        ROOT / "rates" / "50hz"
        / f"{episode}.csv"
    )

    sample_times_ms = np.rint(
        frame["timestamp"].to_numpy() * 1000
    ).astype(np.int64)

    assert sample_times_ms[0] == 0

    assert np.all(
        np.diff(sample_times_ms) == 20
    )

    values = frame[CHANNELS].to_numpy(
        dtype=np.float32
    )

    sensor_data[episode] = (
        sample_times_ms,
        values
    )


# --------------------------------------------------
# BUILD DELAYED SENSOR WINDOWS
# --------------------------------------------------

def build_delayed_windows(delay_ms):

    windows = np.zeros(
        (len(video), 13, 7),
        dtype=np.float32
    )

    for episode in np.unique(episodes):

        rows = np.where(
            episodes == episode
        )[0]

        sample_times, values = sensor_data[episode]

        # The first reading is available as
        # an initial calibration at time zero.
        # Subsequent telemetry is delayed.
        arrival_times = (
            sample_times + delay_ms
        ).copy()

        arrival_times[0] = 0

        # Video frames occur every 40 ms.
        # Existing model queries sensor history
        # every 10 ms over a 120 ms window.
        ending_times = steps[rows] * 40

        query_times = (
            ending_times[:, None]
            - np.arange(12, -1, -1)[None, :] * 10
        )

        assert np.all(query_times >= 0)

        # Find latest measurement that has
        # actually ARRIVED by query time.
        indices = np.searchsorted(
            arrival_times,
            query_times,
            side="right"
        ) - 1

        assert np.all(indices >= 0)

        acquired = sample_times[indices]
        arrived = arrival_times[indices]

        # Verify causal availability.
        assert np.all(
            arrived <= query_times
        )

        assert np.all(
            acquired <= query_times
        )

        windows[rows, :, :6] = values[indices]

        # Keep age relative to acquisition time,
        # matching the model's training format.
        windows[rows, :, 6] = (
            query_times - acquired
        ) / 1000.0

    assert np.isfinite(windows).all()

    return windows


# --------------------------------------------------
# VERIFY ZERO DELAY MATCHES EXPERIMENT 7
# --------------------------------------------------

with np.load(
    ROOT / "aligned/test_50hz.npz"
) as data:

    np.testing.assert_array_equal(
        data["episode"], episodes
    )

    np.testing.assert_array_equal(
        data["step"], steps
    )

    original = data["sensor"].copy()


zero_delay = build_delayed_windows(0)

np.testing.assert_allclose(
    zero_delay,
    original,
    atol=1e-6,
    rtol=0
)

print("0 ms baseline alignment: PASSED")


# --------------------------------------------------
# MODEL PREDICTIONS
# --------------------------------------------------

def predict(model, checkpoint, inputs):

    outputs = []

    with torch.inference_mode():

        for start in range(0, len(inputs), 256):

            batch = torch.from_numpy(
                inputs[start:start + 256]
                .astype(np.float32)
            )

            outputs.append(
                model(batch).numpy()
            )

    output = np.concatenate(
        outputs, axis=0
    )

    return (
        output * checkpoint["target_std"]
        + checkpoint["target_mean"]
    )


def normalize_sensor(raw):

    mean = np.asarray(
        imu_ckpt["sensor_mean"],
        dtype=np.float32
    )

    std = np.asarray(
        imu_ckpt["sensor_std"],
        dtype=np.float32
    )

    motion = (
        raw[..., :6] - mean
    ) / std

    motion = np.clip(
        motion, -10, 10
    )

    age = (
        raw[..., 6:7]
        / float(imu_ckpt["age_scale"])
    )

    combined = np.concatenate(
        [motion, age],
        axis=-1
    )

    return combined.reshape(
        len(raw), 91
    ).astype(np.float32)


# --------------------------------------------------
# RECONSTRUCTION ERRORS
# --------------------------------------------------

def evaluate(prediction):

    position = prediction[:, :3]
    velocity = prediction[:, 3:]

    position_error = np.linalg.norm(
        position - true_position,
        axis=1
    ) * 100

    velocity_error = np.linalg.norm(
        velocity - true_velocity,
        axis=1
    )

    estimated_acceleration = (
        velocity[pairs + 1]
        - velocity[pairs]
    ) / DT

    acceleration_error = np.linalg.norm(
        estimated_acceleration - true_acceleration,
        axis=1
    )

    return {
        "position_cm": float(
            position_error.mean()
        ),
        "velocity_mps": float(
            velocity_error.mean()
        ),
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

baseline_prediction = predict(
    video_model,
    video_ckpt,
    video
)

baseline = evaluate(
    baseline_prediction
)

print("\nVIDEO-ONLY BASELINE")
print("------------------------------")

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


# --------------------------------------------------
# RUN LATENCY EXPERIMENT
# --------------------------------------------------

results = []

for delay in DELAYS_MS:

    raw = build_delayed_windows(delay)

    sensor = normalize_sensor(raw)

    inputs = np.concatenate(
        [video, sensor],
        axis=1
    ).astype(np.float32)

    assert inputs.shape == (957, 2139)

    prediction = predict(
        imu_model,
        imu_ckpt,
        inputs
    )

    metrics = evaluate(prediction)

    results.append({
        "delay_ms": delay,
        **metrics
    })

    print(
        f"{delay:3d} ms | "
        f"Position: {metrics['position_cm']:.4f} cm | "
        f"Velocity: {metrics['velocity_mps']:.4f} m/s | "
        f"Acceleration: "
        f"{metrics['acceleration_mps2']:.4f} m/s^2"
    )


# --------------------------------------------------
# COMPARE AGAINST VIDEO ONLY
# --------------------------------------------------

df = pd.DataFrame(results)

for metric in [
    "position_cm",
    "velocity_mps",
    "acceleration_mps2"
]:

    df[metric + "_benefit_pct"] = (
        (baseline[metric] - df[metric])
        / baseline[metric] * 100
    )


df.to_csv(
    OUT / "latency_results.csv",
    index=False
)

print("\nFINAL LATENCY RESULTS")
print("------------------------------")

print(
    df[
        [
            "delay_ms",
            "position_cm",
            "velocity_mps",
            "acceleration_mps2",
            "failure_rate_pct"
        ]
    ].round(4).to_string(index=False)
)


# --------------------------------------------------
# FIND LOSS OF MULTIMODAL BENEFIT
# --------------------------------------------------

print("\nWHEN DOES SENSOR DATA STOP HELPING?")
print("-----------------------------------")

for metric, label in [
    ("position_cm", "Position"),
    ("velocity_mps", "Velocity"),
    ("acceleration_mps2", "Acceleration")
]:

    worse = df.loc[
        df[metric] >= baseline[metric],
        "delay_ms"
    ]

    if len(worse) > 0:

        print(
            f"{label}: first tested delay "
            f"not better than video-only = "
            f"{int(worse.iloc[0])} ms"
        )

    else:

        print(
            f"{label}: sensor model remains "
            "better through 100 ms"
        )


# --------------------------------------------------
# SAVE COMPARISON GRAPHS
# --------------------------------------------------

metrics = [
    (
        "position_cm",
        "Position error (cm)",
        "position"
    ),
    (
        "velocity_mps",
        "Velocity error (m/s)",
        "velocity"
    ),
    (
        "acceleration_mps2",
        "Acceleration error (m/s^2)",
        "acceleration"
    )
]

for column, ylabel, name in metrics:

    plt.figure(figsize=(7, 4))

    plt.plot(
        df["delay_ms"],
        df[column],
        marker="o",
        label="Video + delayed IMU"
    )

    plt.axhline(
        baseline[column],
        linestyle="--",
        label="Video only"
    )

    plt.xticks(DELAYS_MS)

    plt.xlabel("Telemetry delay (ms)")
    plt.ylabel(ylabel)
    plt.title(f"Latency vs. {ylabel}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUT / f"latency_vs_{name}.png",
        dpi=150
    )

    plt.close()


print("\nLATENCY EVALUATION COMPLETE")
print("Test sequences:", len(video))
print("Acceleration pairs:", len(pairs))
print("Saved results and three graphs.")
