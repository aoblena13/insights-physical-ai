
"""Cache image features from synchronized Week 8 recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SUMMARY = Path("results/week7/dataset_image_summary.csv")
SOURCE = Path("results/week8/sensor_sampling/synchronized")
OUT = Path("results/week8/sensor_sampling/video_features")

OUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
RATE = 25.0


def main():

    summary = pd.read_csv(SUMMARY)
    assert len(summary) == 100

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    weights = ResNet18_Weights.DEFAULT
    transform = weights.transforms()

    encoder = resnet18(weights=weights)
    encoder.fc = nn.Identity()
    encoder.eval().to(device)

    print("Device:", device)
    print("Extracting features from new synchronized images...")

    results = {
        split: {
            key: []
            for key in (
                "features", "position", "velocity",
                "episode", "step", "timestamp"
            )
        }
        for split in ("train", "validation", "test")
    }

    for count, item in enumerate(
        summary.itertuples(index=False), start=1
    ):

        episode = str(item.episode)
        split = str(item.split)
        folder = SOURCE / episode

        truth = pd.read_csv(
            folder / "ground_truth.csv"
        ).sort_values("step")

        steps = np.arange(len(truth))

        np.testing.assert_array_equal(
            truth["step"].to_numpy(), steps
        )

        np.testing.assert_allclose(
            truth["timestamp"].to_numpy(),
            steps / RATE,
            rtol=0,
            atol=1e-7
        )

        assert len(truth) == int(item.num_pairs), episode
        assert len(truth) >= 4

        frames = folder / "frames"

        assert len(
            list(frames.glob("step_*.png"))
        ) == len(truth), episode

        frame_features = []

        for start in range(0, len(truth), BATCH_SIZE):

            end = min(
                start + BATCH_SIZE, len(truth)
            )

            tensors = []

            for step in range(start, end):

                path = frames / f"step_{step:03d}.png"

                with Image.open(path) as im:
                    tensors.append(
                        transform(im.convert("RGB"))
                    )

            with torch.inference_mode():

                batch = torch.stack(tensors).to(device)

                extracted = (
                    encoder(batch).cpu().numpy()
                )

            frame_features.append(
                extracted.astype(np.float32)
            )

        image_features = np.concatenate(
            frame_features, axis=0
        )

        assert image_features.shape == (
            len(truth), 512
        )

        xyz = truth[
            ["x", "y", "z"]
        ].to_numpy(dtype=np.float32)

        t = np.arange(3, len(truth))

        # Four consecutive video frames per example.
        windows = np.stack(
            [
                image_features[t - 3],
                image_features[t - 2],
                image_features[t - 1],
                image_features[t]
            ],
            axis=1
        ).reshape(-1, 2048)

        destination = results[split]

        destination["features"].append(windows)
        destination["position"].append(xyz[t])

        destination["velocity"].append(
            (xyz[t] - xyz[t - 1]) / 0.04
        )

        destination["episode"].append(
            np.full(len(t), episode)
        )

        destination["step"].append(
            t.astype(np.int32)
        )

        destination["timestamp"].append(
            (t / RATE).astype(np.float32)
        )

        if count % 10 == 0 or count == len(summary):
            print(
                f"Processed {count}/{len(summary)} episodes",
                flush=True
            )

    for split, fields in results.items():

        arrays = {
            key: np.concatenate(chunks)
            for key, chunks in fields.items()
        }

        n = len(arrays["features"])

        assert arrays["features"].shape == (
            n, 2048
        )

        output = OUT / f"{split}_temporal.npz"

        np.savez(output, **arrays)

        print(
            f"{split:10s}: {n:4d} aligned sequences "
            f"-> {output}"
        )

    print("SYNCHRONIZED VIDEO FEATURES COMPLETE")


if __name__ == "__main__":
    main()
