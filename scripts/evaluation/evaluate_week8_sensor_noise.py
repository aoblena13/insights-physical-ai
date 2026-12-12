
"""Week 8 Experiment 8: sensor noise robustness."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt


ROOT = Path("results/week8/sensor_sampling")
OUT = Path("results/week8/sensor_noise")
OUT.mkdir(parents=True, exist_ok=True)

RATE = 50
DT = 0.04
TRIALS = 5

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

# Noise standard deviation as a fraction
# of each channel's training standard deviation.
LEVELS = {
    "perfect": 0.00,
    "low": 0.05,
    "medium": 0.20,
    "high": 0.50,
}

torch.set_num_threads(min(4, torch.get_num_threads()))


# --------------------------------------------------
# LOAD THE TRAINED VIDEO + IMU MODEL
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


checkpoint = torch.load(
    ROOT / "models/video_imu_model.pt",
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

sensor_mean = np.asarray(
    checkpoint["sensor_mean"],
    dtype=np.float32
)

sensor_std = np.asarray(
    checkpoint["sensor_std"],
    dtype=np.float32
)

target_mean = np.asarray(
    checkpoint["target_mean"],
    dtype=np.float32
)

target_std = np.asarray(
    checkpoint["target_std"],
    dtype=np.float32
)

age_scale = float(checkpoint["age_scale"])


# --------------------------------------------------
# LOAD THE SYNCHRONIZED VIDEO AND LABELS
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

# Find consecutive steps within each episode.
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
# LOAD CLEAN 50 HZ SENSOR MEASUREMENTS
# --------------------------------------------------

episode_data = {}

for episode in np.unique(episodes):

    frame = pd.read_csv(
        ROOT / "rates/50hz" / f"{episode}.csv"
    )

    times = frame["timestamp"].to_numpy(
        dtype=np.float64
    )

    ticks = np.rint(times * 100).astype(np.int64)

    np.testing.assert_allclose(
        times,
        ticks / 100,
        atol=1e-7,
        rtol=0
    )

    assert ticks[0] == 0
    assert np.all(np.diff(ticks) == 2)

    values = frame[CHANNELS].to_numpy(
        dtype=np.float32
    )

    episode_data[episode] = (ticks, values)


# --------------------------------------------------
# APPLY NOISE TO REAL SENSOR SAMPLES
# --------------------------------------------------

def build_sensor_windows(noise_fraction, trial):

    rng = np.random.default_rng(2000 + trial)

    windows = np.zeros(
        (len(video), 13, 7),
        dtype=np.float32
    )

    for episode in np.unique(episodes):

        rows = np.where(episodes == episode)[0]

        sample_ticks, clean_values = (
            episode_data[episode]
        )

        values = clean_values.copy()

        if noise_fraction > 0:

            # Add noise once per REAL sensor sample.
            # The same noisy sample will be reused
            # until another measurement arrives.
            noise = rng.standard_normal(
                values.shape
            ).astype(np.float32)

            values += (
                noise
                * sensor_std[None, :]
                * noise_fraction
            )

        # Each video step represents 4 ticks
        # of the 100 Hz reference clock.
        ending_ticks = steps[rows] * 4

        query_ticks = (
            ending_ticks[:, None]
            - np.arange(12, -1, -1)[None, :]
        )

        assert np.all(query_ticks >= 0)

        # Most recent measurement at or before
        # each requested timestamp.
        indices = np.searchsorted(
            sample_ticks,
            query_ticks,
            side="right"
        ) - 1

        assert np.all(indices >= 0)

        selected_ticks = sample_ticks[indices]

        # Never use measurements from the future.
        assert np.all(
            selected_ticks <= query_ticks
        )

        windows[rows, :, :6] = values[indices]

        windows[rows, :, 6] = (
            query_ticks - selected_ticks
        ) / 100.0

    assert np.isfinite(windows).all()

    return windows


# --------------------------------------------------
# VERIFY PERFECT CONDITION MATCHES EXPERIMENT 7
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

    original_windows = data["sensor"].copy()


perfect_windows = build_sensor_windows(0.0, 0)

np.testing.assert_allclose(
    perfect_windows,
    original_windows,
    atol=1e-6,
    rtol=0
)

print("Perfect sensor alignment: PASSED")


# --------------------------------------------------
# NORMALIZE AND PREDICT
# --------------------------------------------------

def predict(sensor_windows):

    motion = (
        sensor_windows[..., :6]
        - sensor_mean
    ) / sensor_std

    motion = np.clip(motion, -10, 10)

    age = (
        sensor_windows[..., 6:7]
        / age_scale
    )

    sensor_input = np.concatenate(
        [motion, age],
        axis=-1
    ).reshape(len(video), 91)

    combined = np.concatenate(
        [video, sensor_input],
        axis=1
    ).astype(np.float32)

    assert combined.shape == (957, 2139)

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(combined), 256):

            batch = torch.from_numpy(
                combined[start:start + 256]
            )

            predictions.append(
                model(batch).numpy()
            )

    normalized = np.concatenate(
        predictions,
        axis=0
    )

    return (
        normalized * target_std
        + target_mean
    )


# --------------------------------------------------
# EVALUATION METRICS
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

    acceleration = (
        velocity[pairs + 1]
        - velocity[pairs]
    ) / DT

    acceleration_error = np.linalg.norm(
        acceleration - true_acceleration,
        axis=1
    )

    return {
        "position_cm": position_error.mean(),
        "velocity_mps": velocity_error.mean(),
        "acceleration_mps2": acceleration_error.mean(),
        "failure_rate_pct": (
            np.mean(position_error > 5) * 100
        )
    }


# --------------------------------------------------
# RUN NOISE EXPERIMENTS
# --------------------------------------------------

results = []

for condition, fraction in LEVELS.items():

    repeat_count = (
        1 if condition == "perfect" else TRIALS
    )

    for trial in range(repeat_count):

        windows = build_sensor_windows(
            fraction, trial
        )

        prediction = predict(windows)

        metrics = evaluate(prediction)

        results.append({
            "condition": condition,
            "noise_fraction": fraction,
            "trial": trial,
            **metrics
        })

    print(
        f"{condition:7s} | "
        f"{repeat_count} trial(s) completed",
        flush=True
    )


# --------------------------------------------------
# SAVE RESULTS AND SUMMARY
# --------------------------------------------------

df = pd.DataFrame(results)

df.to_csv(
    OUT / "sensor_noise_trials.csv",
    index=False
)

metric_columns = [
    "position_cm",
    "velocity_mps",
    "acceleration_mps2",
    "failure_rate_pct",
]

summary_rows = []

for condition, fraction in LEVELS.items():

    subset = df[
        df["condition"] == condition
    ]

    row = {
        "condition": condition,
        "noise_fraction": fraction,
        "trials": len(subset),
    }

    for metric in metric_columns:

        row[metric] = subset[metric].mean()

        row[metric + "_std"] = (
            subset[metric].std(ddof=0)
        )

    summary_rows.append(row)


summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "sensor_noise_results.csv",
    index=False
)

print("\nFINAL SENSOR NOISE RESULTS")
print("-------------------------------")

print(
    summary[
        [
            "condition",
            "position_cm",
            "velocity_mps",
            "acceleration_mps2",
            "failure_rate_pct"
        ]
    ].round(4).to_string(index=False)
)


# --------------------------------------------------
# GENERATE COMPARISON GRAPHS
# --------------------------------------------------

for metric in metric_columns:

    plt.figure(figsize=(7, 4))

    x = np.arange(len(summary))

    plt.errorbar(
        x,
        summary[metric],
        yerr=summary[metric + "_std"],
        marker="o",
        capsize=4
    )

    plt.xticks(
        x,
        summary["condition"].tolist()
    )

    plt.xlabel("Sensor noise level")
    plt.ylabel(metric.replace("_", " "))
    plt.title("Sensor Noise vs. " + metric)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUT / f"noise_vs_{metric}.png",
        dpi=150
    )

    plt.close()


print("\nSENSOR NOISE EVALUATION COMPLETE")
print("Sampling rate: 50 Hz")
print("Test sequences:", len(video))
print("Acceleration pairs:", len(pairs))
print("Saved results and four graphs.")
