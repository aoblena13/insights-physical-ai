
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torch import nn

root = Path("results/week8/camera_angle")
output = root / "features"
output.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(
    "results/week7/dataset_image_summary.csv"
)

views = [
    "original",
    "front",
    "45_degree",
    "side",
    "overhead"
]

weights = ResNet18_Weights.DEFAULT
encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()

transform = weights.transforms()

def load_image(path):
    with Image.open(path) as image:
        return transform(image.convert("RGB"))

for view in views:
    for split in ["train", "validation", "test"]:

        paths = []
        positions = []
        episodes = []
        steps = []

        subset = summary[summary["split"] == split]

        for row in subset.itertuples(index=False):
            folder = root / row.episode
            labels = pd.read_csv(
                folder / "ground_truth.csv"
            )

            assert len(labels) == row.num_pairs
            assert labels["episode"].eq(row.episode).all()
            assert labels["split"].eq(split).all()
            assert labels["step"].tolist() == list(
                range(len(labels))
            )

            for label in labels.itertuples(index=False):
                path = (
                    folder / view
                    / f"step_{int(label.step):03d}.png"
                )

                if not path.exists():
                    raise FileNotFoundError(path)

                paths.append(path)
                positions.append([
                    label.x, label.y, label.z
                ])
                episodes.append(row.episode)
                steps.append(label.step)

        features = np.empty(
            (len(paths), 512),
            dtype=np.float32
        )

        for start in range(0, len(paths), 32):
            batch = torch.stack([
                load_image(path)
                for path in paths[start:start + 32]
            ])

            with torch.inference_mode():
                result = encoder(batch).numpy()

            features[start:start + len(result)] = result

        filename = output / f"{view}_{split}.npz"

        np.savez_compressed(
            filename,
            features=features,
            xyz=np.asarray(positions, dtype=np.float32),
            episode=np.asarray(episodes),
            step=np.asarray(steps, dtype=np.int32)
        )

        print(
            f"{view:10s} | {split:10s} | "
            f"{len(paths)} frames | "
            f"{features.shape}",
            flush=True
        )

print("\nAll camera features saved successfully.")
