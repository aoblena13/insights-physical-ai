
"""Week 8 Experiment 7: align sensor histories with video."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/week8/sensor_sampling")
VIDEO = ROOT / "video_features"
RATES = ROOT / "rates"
OUT = ROOT / "aligned"

OUT.mkdir(parents=True, exist_ok=True)

SAMPLE_RATES = [100, 50, 25, 10, 5, 1]
SPLITS = ["train", "validation", "test"]

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

# Four 25 FPS frames span 0.12 seconds.
# Represent the window using 13 timestamps at 100 Hz.
WINDOW_TICKS = 13


def build_split(split):

    with np.load(VIDEO / f"{split}_temporal.npz") as data:
        episodes = data["episode"].copy()
        steps = data["step"].copy()
        timestamps = data["timestamp"].copy()

    n = len(steps)

    assert len(episodes) == n
    assert len(timestamps) == n

    print(f"\n{split.upper()}: {n} video sequences")

    for rate in SAMPLE_RATES:

        stride = 100 // rate

        # 6 IMU values plus age of latest measurement.
        windows = np.zeros(
            (n, WINDOW_TICKS, 7),
            dtype=np.float32
        )

        for episode in np.unique(episodes):

            row_ids = np.where(episodes == episode)[0]

            sensor_path = (
                RATES / f"{rate}hz" / f"{episode}.csv"
            )

            sensor = pd.read_csv(sensor_path)

            sample_times = sensor[
                "timestamp"
            ].to_numpy(dtype=np.float64)

            sample_ticks = np.rint(
                sample_times * 100
            ).astype(np.int64)

            np.testing.assert_allclose(
                sample_times,
                sample_ticks / 100,
                atol=1e-7,
                rtol=0
            )

            assert sample_ticks[0] == 0
            assert np.all(np.diff(sample_ticks) == stride)

            values = sensor[
                CHANNELS
            ].to_numpy(dtype=np.float32)

            assert np.isfinite(values).all()

            # Each video frame occurs at a multiple
            # of four 100-Hz ticks.
            ending_ticks = steps[row_ids] * 4

            query_ticks = (
                ending_ticks[:, None]
                - np.arange(
                    WINDOW_TICKS - 1,
                    -1,
                    -1
                )[None, :]
            )

            assert np.all(query_ticks >= 0)

            # Find most recent REAL sensor sample
            # at or before each requested time.
            indices = np.searchsorted(
                sample_ticks,
                query_ticks,
                side="right"
            ) - 1

            assert np.all(indices >= 0)

            selected_ticks = sample_ticks[indices]

            # Prevent future sensor information
            # from entering the model.
            assert np.all(
                selected_ticks <= query_ticks
            )

            age_seconds = (
                query_ticks - selected_ticks
            ) / 100.0

            windows[row_ids, :, :6] = values[indices]

            windows[row_ids, :, 6] = age_seconds

        assert np.isfinite(windows).all()

        # Confirm sensor windows end at the
        # corresponding video timestamps.
        np.testing.assert_allclose(
            steps / 25,
            timestamps,
            atol=1e-6,
            rtol=0
        )

        destination = OUT / f"{split}_{rate}hz.npz"

        np.savez_compressed(
            destination,
            sensor=windows,
            episode=episodes,
            step=steps
        )

        print(
            f"{rate:3d} Hz | "
            f"{windows.shape} | "
            "No future samples: PASSED"
        )


def main():

    for split in SPLITS:
        build_split(split)

    print("\nSENSOR ALIGNMENT COMPLETE")
    print("All six rates prepared.")
    print("Video and sensor sequences aligned.")


if __name__ == "__main__":
    main()
