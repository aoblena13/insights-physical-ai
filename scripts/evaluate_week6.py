
import pandas as pd
from pathlib import Path

from src.evaluation.metrics import (
    position_mae,
    position_rmse,
    velocity_mae,
    velocity_rmse,
    acceleration_rmse
)

# Our Week 6 reconstruction experiments
experiments = {
    "Video only": "reconstructed_gripper_xyz.csv",
    "Video + Actions": "video_actions_reconstruction.csv",
    "Video + IMU": "video_imu_reconstruction.csv",
    "Video + Actions + IMU": "video_actions_imu_reconstruction.csv",
    "Calibrated Fusion": "calibrated_fusion_reconstruction.csv"
}

folder = Path("results/week6")

results = []

for method, filename in experiments.items():

    file_path = folder / filename
    df = pd.read_csv(file_path)

    # Required columns
    gt_cols = ["actual_x", "actual_y", "actual_z"]
    rec_cols = ["estimated_x", "estimated_y", "estimated_z"]

    required = ["step"] + gt_cols + rec_cols

    if not all(col in df.columns for col in required):
        print(f"Skipping {method}: different CSV columns")
        print("Available columns:", df.columns.tolist())
        continue

    # Keep valid, time-ordered observations
    df = df.dropna(subset=required).sort_values("step")

    if len(df) < 3 or not df["step"].is_unique:
        print(f"Skipping {method}: insufficient or duplicate steps")
        continue

    ground_truth = df[gt_cols].to_numpy(dtype=float)
    reconstructed = df[rec_cols].to_numpy(dtype=float)
    steps = df["step"].to_numpy()

    # Calculate all available motion metrics
    results.append({
        "Method": method,
        "Steps": len(df),
        "Position MAE (m)": position_mae(
            ground_truth, reconstructed
        ),
        "Position RMSE (m)": position_rmse(
            ground_truth, reconstructed
        ),
        "Velocity MAE (m/s)": velocity_mae(
            ground_truth, reconstructed, steps=steps
        ),
        "Velocity RMSE (m/s)": velocity_rmse(
            ground_truth, reconstructed, steps=steps
        ),
        "Acceleration RMSE (m/s²)": acceleration_rmse(
            ground_truth, reconstructed, steps=steps
        )
    })

# Print comparison table
results_df = pd.DataFrame(results)

if not results_df.empty:
    print("\n===== WEEK 6 BENCHMARK RESULTS =====")
    print(results_df.round(5).to_string(index=False))

    # Save results for future analysis
    results_df.to_csv(
        folder / "benchmark_results.csv",
        index=False
    )

    print("\nResults saved to results/week6/benchmark_results.csv")
else:
    print("\nNo compatible reconstruction files found.")
