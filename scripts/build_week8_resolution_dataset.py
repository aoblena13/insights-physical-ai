from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

week7 = Path("results/week7")
week8 = Path("results/week8")
output = week8 / "resolution"
output.mkdir(parents=True, exist_ok=True)

# Same 162 test moments used in Experiment 1
data = np.load(week8 / "test_25fps.npz")

episodes = data["episode"]
source_steps = data["source_steps"]

assert data["features"].shape == (162, 2048)
assert source_steps.shape == (162, 4)

# Recover the original images in exact sequence order
image_paths = []

for episode, steps in zip(episodes, source_steps):
    for step in steps:
        path = (
            week7 / "images" / "test"
            / str(episode)
            / f"step_{int(step):03d}.png"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        image_paths.append(path)

# Load the original frozen ResNet18 encoder
weights = ResNet18_Weights.DEFAULT
encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()

transform = weights.transforms()

resolutions = [480, 320, 224, 160, 112, 80]

for resolution in resolutions:

    if resolution == 480:
        # Original features: already verified in Step 2
        features = data["features"].astype(np.float32)

    else:
        batches = []

        for start in range(0, len(image_paths), 32):
            paths = image_paths[start:start + 32]
            tensors = []

            for path in paths:
                with Image.open(path) as image:
                    image = image.convert("RGB")

                    # Remove visual detail by downsampling
                    image = image.resize(
                        (resolution, resolution),
                        Image.Resampling.LANCZOS
                    )

                    # Same ResNet18 preprocessing as Week 7
                    tensors.append(transform(image))

            batch = torch.stack(tensors)

            with torch.inference_mode():
                result = encoder(batch).numpy()

            batches.append(result)

        features = (
            np.concatenate(batches, axis=0)
            .reshape(len(episodes), 2048)
            .astype(np.float32)
        )

    filename = output / f"test_{resolution}px.npz"

    np.savez_compressed(
        filename,
        features=features,
        position=data["position"],
        velocity=data["velocity"],
        episode=episodes,
        step=data["step"],
        source_steps=source_steps
    )

    print(
        f"{resolution}x{resolution} | "
        f"{len(features)} sequences | "
        f"Features: {features.shape}"
    )

print("\nResolution datasets created successfully.")