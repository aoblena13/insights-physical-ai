
"""Calculate comparable Week 6 reconstruction RMSE metrics."""

from pathlib import Path
import numpy as np
import pandas as pd

folder = Path("results/week6")
output = Path("results/week8/deliverable")
output.mkdir(parents=True, exist_ok=True)

files = {
    "RGB only": "reconstructed_gripper_xyz.csv",
    "RGB + Actions": "video_actions_reconstruction.csv",
    "RGB + IMU": "video_imu_reconstruction.csv",
    "RGB + Actions + IMU": "video_actions_imu_reconstruction.csv",
}

DT = 0.04
results = []

reference_steps = None
reference_truth = None

for name, filename in files.items():

    df = pd.read_csv(folder / filename)
    df = df.sort_values("step").reset_index(drop=True)

    steps = df["step"].to_numpy()

    estimated = df[
        ["estimated_x", "estimated_y", "estimated_z"]
    ].to_numpy(dtype=float)

    actual = df[
        ["actual_x", "actual_y", "actual_z"]
    ].to_numpy(dtype=float)

    # Verify all four configurations use identical samples.
    if reference_steps is None:
        reference_steps = steps.copy()
        reference_truth = actual.copy()
    else:
        np.testing.assert_array_equal(
            steps, reference_steps
        )
        np.testing.assert_allclose(
            actual, reference_truth,
            rtol=0, atol=1e-6
        )

    # Position RMSE.
    position_error = estimated - actual

    position_rmse = np.sqrt(
        np.mean(np.sum(position_error ** 2, axis=1))
    ) * 100

    # Velocity: only adjacent simulation steps.
    adjacent = np.diff(steps) == 1

    estimated_velocity = np.diff(estimated, axis=0) / DT
    actual_velocity = np.diff(actual, axis=0) / DT

    velocity_error = (
        estimated_velocity - actual_velocity
    )[adjacent]

    velocity_rmse = np.sqrt(
        np.mean(np.sum(velocity_error ** 2, axis=1))
    )

    # Acceleration: only three consecutive steps.
    consecutive = (
        (np.diff(steps)[:-1] == 1)
        & (np.diff(steps)[1:] == 1)
    )

    estimated_acceleration = (
        estimated[2:] - 2 * estimated[1:-1] + estimated[:-2]
    ) / DT ** 2

    actual_acceleration = (
        actual[2:] - 2 * actual[1:-1] + actual[:-2]
    ) / DT ** 2

    acceleration_error = (
        estimated_acceleration - actual_acceleration
    )[consecutive]

    acceleration_rmse = np.sqrt(
        np.mean(np.sum(acceleration_error ** 2, axis=1))
    )

    results.append({
        "configuration": name,
        "position_rmse_cm": position_rmse,
        "velocity_rmse_mps": velocity_rmse,
        "acceleration_rmse_mps2": acceleration_rmse,
        "position_samples": len(steps),
        "velocity_pairs": int(adjacent.sum()),
        "acceleration_triples": int(consecutive.sum()),
        "orientation_error": "Not measured",
    })

summary = pd.DataFrame(results)

destination = output / "week6_supporting_rmse.csv"
summary.to_csv(destination, index=False)

print("\nWEEK 6 SUPPORTING RMSE COMPARISON")
print("--------------------------------")
print(summary.round(4).to_string(index=False))
print("\nSaved:", destination)
print("Sample and ground-truth alignment: PASSED")
