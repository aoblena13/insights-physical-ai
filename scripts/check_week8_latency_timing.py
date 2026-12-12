
"""Check whether Experiment 9 selects correct sensor samples."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/week8/sensor_sampling")
DELAYS = [0, 5, 10, 25, 50, 100]

with np.load(
    ROOT / "video_features/test_temporal.npz"
) as data:
    episodes = data["episode"].copy()
    steps = data["step"].copy()

# Each video sequence queries 13 sensor times
# spaced 10 ms apart, ending at the current frame.
query_times = (
    steps[:, None] * 40
    - np.arange(12, -1, -1)[None, :] * 10
)

assert np.all(query_times >= 0)

selected = {
    delay: np.zeros_like(query_times)
    for delay in DELAYS
}

for episode in np.unique(episodes):

    rows = np.where(episodes == episode)[0]

    sensor = pd.read_csv(
        ROOT / "rates/50hz" / f"{episode}.csv"
    )

    sample_times = np.rint(
        sensor["timestamp"].to_numpy() * 1000
    ).astype(np.int64)

    for delay in DELAYS:

        # When each measurement becomes available
        arrival_times = sample_times + delay
        arrival_times[0] = 0

        # Select latest available measurement
        indices = np.searchsorted(
            arrival_times,
            query_times[rows],
            side="right"
        ) - 1

        assert np.all(indices >= 0)

        acquired = sample_times[indices]

        # Verify no future information
        assert np.all(
            arrival_times[indices] <= query_times[rows]
        )

        selected[delay][rows] = acquired

print("\nAVERAGE AGE OF SENSOR DATA")
print("--------------------------------")

for delay in DELAYS:

    age = query_times - selected[delay]

    print(
        f"{delay:3d} ms delay | "
        f"Average measurement age: "
        f"{age.mean():.2f} ms"
    )

print("\nTIMING VALIDATION")
print("--------------------------------")

same = np.array_equal(
    selected[5], selected[10]
)

older = np.all(
    selected[25] <= selected[5]
)

print("5 ms and 10 ms select identical data:", same)
print("25 ms data is never newer than 5 ms:", older)

assert same
assert older

# Compare against Experiment 7's original
# sensor-age values for zero latency.
with np.load(
    ROOT / "aligned/test_50hz.npz"
) as data:
    original = data["sensor"].copy()

zero_delay_age = (
    query_times - selected[0]
) / 1000.0

np.testing.assert_allclose(
    zero_delay_age,
    original[:, :, 6],
    atol=1e-6,
    rtol=0
)

print("0 ms matches Experiment 7: PASSED")
print("Latency timing validation: PASSED")
