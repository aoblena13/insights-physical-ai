
"""Evaluate all four INSIGHTS configurations on the same benchmark."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Reuse our verified RGB features, IMU windows,
# ground truth, and existing RGB/IMU evaluations.
from scripts.evaluation import evaluate_week8_benchmark_imu as base


ROOT = Path("results/week8/insights_vs_pristine")
MODELS = Path("results/week8/sensor_sampling/models")
DT = 0.04

torch.set_num_threads(min(4, torch.get_num_threads()))


# --------------------------------------------------
# LOAD BENCHMARK ACTIONS
# --------------------------------------------------

actions = np.load(
    "results/benchmark_actions.npy"
).astype(np.float32)

assert actions.shape == (100, 4)

steps = base.sensor_steps.astype(int)

np.testing.assert_array_equal(
    steps,
    np.arange(4, 101)
)

# Three actions between four consecutive video frames.
action_windows = np.stack([
    actions[step - 3:step].reshape(12)
    for step in steps
]).astype(np.float32)

assert action_windows.shape == (97, 12)

# Match the exact input order used during training:
# video features, action history, then optional IMU.
video_actions = np.concatenate(
    [base.video_features, action_windows],
    axis=1
).astype(np.float32)

assert video_actions.shape == (97, 2060)

print("\nBenchmark action alignment: PASSED")


# --------------------------------------------------
# EVALUATE ONE TRAINED ACTION MODEL
# --------------------------------------------------

def evaluate(name, use_imu):

    checkpoint = torch.load(
        MODELS / f"{name}_model.pt",
        map_location="cpu",
        weights_only=False
    )

    input_size = int(checkpoint["input_size"])

    model = base.ReconstructionModel(input_size)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    if use_imu:

        mean = np.asarray(
            checkpoint["sensor_mean"],
            dtype=np.float32
        )

        std = np.asarray(
            checkpoint["sensor_std"],
            dtype=np.float32
        )

        age_scale = float(checkpoint["age_scale"])

        motion = (
            base.sensor_windows[:, :, :6] - mean
        ) / std

        motion = np.clip(motion, -10, 10)

        age = (
            base.sensor_windows[:, :, 6:7]
            / age_scale
        )

        normalized_imu = np.concatenate(
            [motion, age],
            axis=2
        ).reshape(97, 91)

        inputs = np.concatenate(
            [video_actions, normalized_imu],
            axis=1
        )

    else:

        inputs = video_actions

    inputs = inputs.astype(np.float32)

    assert inputs.shape == (97, input_size)
    assert np.isfinite(inputs).all()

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

    # Euclidean errors in 3D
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

    return {
        "configuration": (
            "INSIGHTS RGB + Actions + IMU"
            if use_imu
            else "INSIGHTS RGB + Actions"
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
# RUN BOTH ACTION MODELS
# --------------------------------------------------

print("Evaluating RGB + Actions...", flush=True)

actions_result = evaluate(
    "video_actions",
    use_imu=False
)

print("Evaluating RGB + Actions + IMU...", flush=True)

combined_result = evaluate(
    "video_actions_imu",
    use_imu=True
)


# --------------------------------------------------
# COMBINE WITH EXISTING RGB AND RGB+IMU RESULTS
# --------------------------------------------------

baseline_file = (
    ROOT / "benchmark_imu_model_rmse.csv"
)

baseline_results = pd.read_csv(baseline_file)

assert len(baseline_results) == 2

results = pd.concat(
    [
        baseline_results,
        pd.DataFrame([
            actions_result,
            combined_result
        ])
    ],
    ignore_index=True
)

assert len(results) == 4


# --------------------------------------------------
# SAVE AND PRINT FINAL COMPARISON
# --------------------------------------------------

output = ROOT / "benchmark_four_model_rmse.csv"

results.to_csv(output, index=False)

print("\nWEEK 8 - FOUR CONFIGURATION COMPARISON")
print("------------------------------------------------")

columns = [
    "configuration",
    "position_rmse_cm",
    "velocity_rmse_mps",
    "acceleration_rmse_mps2",
    "orientation_error"
]

print(
    results[columns].round(4).to_string(index=False)
)

print("\nAll configurations evaluated on:")
print("97 matched INSIGHTS video sequences")
print("100 Hz synchronized virtual IMU")
print("100 recorded benchmark actions")
print("Same benchmark ground truth")
print("\nSaved:", output)
print("EVALUATION COMPLETE")
