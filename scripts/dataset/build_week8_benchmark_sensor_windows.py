
"""Prepare synchronized IMU windows for Week 8 Experiment 10."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/week8/insights_vs_pristine")

SOURCE = ROOT / "benchmark_imu_100hz.csv"
OUTPUT = ROOT / "benchmark_imu_windows_100hz.npz"

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

SENSOR_RATE = 100
VIDEO_RATE = 25
WINDOW_TICKS = 13

# Four-frame sequences end at benchmark steps 4 through 100.
steps = np.arange(4, 101, dtype=np.int32)

sensor = pd.read_csv(SOURCE)

# Verify timestamps and sensor measurements.
sample_times = sensor["timestamp"].to_numpy(
    dtype=np.float64
)

sample_ticks = np.rint(
    sample_times * SENSOR_RATE
).astype(np.int64)

np.testing.assert_array_equal(
    sample_ticks,
    np.arange(401)
)

values = sensor[CHANNELS].to_numpy(
    dtype=np.float32
)

assert values.shape == (401, 6)
assert np.isfinite(values).all()

# Each simulation step corresponds to 4 sensor ticks.
ending_ticks = steps * (
    SENSOR_RATE // VIDEO_RATE
)

# Build 13-tick history ending at each video step.
query_ticks = (
    ending_ticks[:, None]
    - np.arange(
        WINDOW_TICKS - 1, -1, -1
    )[None, :]
)

assert np.all(query_ticks >= 0)
assert np.all(query_ticks <= 400)

# Find the most recent available sensor measurement.
indices = np.searchsorted(
    sample_ticks,
    query_ticks,
    side="right"
) - 1

assert np.all(indices >= 0)

selected_ticks = sample_ticks[indices]

# Ensure no future measurements are used.
assert np.all(selected_ticks <= query_ticks)

age_seconds = (
    query_ticks - selected_ticks
) / SENSOR_RATE

windows = np.zeros(
    (len(steps), WINDOW_TICKS, 7),
    dtype=np.float32
)

windows[:, :, :6] = values[indices]
windows[:, :, 6] = age_seconds

assert windows.shape == (97, 13, 7)
assert np.isfinite(windows).all()

np.savez_compressed(
    OUTPUT,
    sensor=windows,
    step=steps,
    timestamp=steps / VIDEO_RATE
)

print("\nWEEK 8 BENCHMARK SENSOR ALIGNMENT")
print("--------------------------------")
print("Video sequences:", len(steps))
print("Sensor window shape:", windows.shape)
print("Sensor rate: 100 Hz")
print("First video step:", steps[0])
print("Last video step:", steps[-1])
print("No future sensor samples: PASSED")
print("Sensor alignment: PASSED")
print("Saved:", OUTPUT)
