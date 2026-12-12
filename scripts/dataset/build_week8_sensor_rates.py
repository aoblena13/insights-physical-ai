
"""Week 8 Experiment 7: downsample virtual IMU recordings."""

from pathlib import Path
import numpy as np
import pandas as pd

SOURCE = Path(
    "results/week8/sensor_sampling/synchronized"
)

OUTPUT = Path(
    "results/week8/sensor_sampling/rates"
)

RATES = [100, 50, 25, 10, 5, 1]

COLUMNS = [
    "timestamp", "ax", "ay", "az",
    "gx", "gy", "gz"
]


def main():

    episodes = sorted(
        p for p in SOURCE.glob("episode_*")
        if p.is_dir()
    )

    if len(episodes) != 100:
        raise RuntimeError(
            f"Expected 100 episodes, found {len(episodes)}"
        )

    totals = {rate: 0 for rate in RATES}
    summary_rows = []

    for episode_dir in episodes:

        episode = episode_dir.name

        sensor = pd.read_csv(
            episode_dir / "imu_100hz.csv"
        )

        truth = pd.read_csv(
            episode_dir / "ground_truth.csv"
        )

        # Confirm the synchronized source data.
        assert list(sensor.columns) == COLUMNS

        assert len(sensor) == (
            4 * (len(truth) - 1) + 1
        )

        np.testing.assert_allclose(
            sensor["timestamp"].to_numpy()[::4],
            truth["timestamp"].to_numpy(),
            atol=1e-7,
            rtol=0
        )

        for rate in RATES:

            # Integer divisions of 100 Hz.
            stride = 100 // rate

            # Keep real recorded samples.
            # Do not interpolate.
            indices = np.arange(
                0,
                len(sensor),
                stride
            )

            reduced = sensor.iloc[
                indices
            ].copy()

            reduced.reset_index(
                drop=True,
                inplace=True
            )

            # Verify sample times.
            np.testing.assert_allclose(
                reduced["timestamp"].to_numpy(),
                indices * 0.01,
                atol=1e-7,
                rtol=0
            )

            destination = (
                OUTPUT / f"{rate}hz"
            )

            destination.mkdir(
                parents=True,
                exist_ok=True
            )

            reduced.to_csv(
                destination / f"{episode}.csv",
                index=False
            )

            totals[rate] += len(reduced)

            summary_rows.append({
                "episode": episode,
                "rate_hz": rate,
                "samples": len(reduced),
                "duration_s": float(
                    truth["timestamp"].iloc[-1]
                )
            })

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT / "sampling_summary.csv",
        index=False
    )

    print("\nSENSOR SAMPLING DATASETS")
    print("-------------------------------")

    for rate in RATES:
        print(
            f"{rate:3d} Hz | "
            f"{totals[rate]:5d} total samples"
        )

    print("\nEpisodes:", len(episodes))
    print("Downsampling validation: PASSED")
    print("Sensor datasets saved.")


if __name__ == "__main__":
    main()
