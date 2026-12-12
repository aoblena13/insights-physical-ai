
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torch import nn

camera_root = Path("results/week8/camera_angle")
occlusion_root = Path("results/week8/occlusion")
output = occlusion_root / "features"
output.mkdir(parents=True, exist_ok=True)

# Original camera data, with correct replayed labels
source = np.load(
    camera_root / "features/45_degree_test.npz"
)

temporal = np.load(
    camera_root / "temporal/45_degree_test.npz"
)

episodes = source["episode"]
steps = source["step"]
xyz = source["xyz"]

assert len(steps) == 1002

# Build four-frame sequence indices
windows = []

for episode in dict.fromkeys(episodes):
    ids = np.where(episodes == episode)[0]
    ids = ids[np.argsort(steps[ids])]

    assert np.array_equal(
        steps[ids], np.arange(len(ids))
    )

    for j in range(3, len(ids)):
        windows.append(ids[j-3:j+1])

windows = np.asarray(windows)

assert windows.shape == (957, 4)

# Verify alignment with existing temporal dataset
np.testing.assert_array_equal(
    xyz[windows[:, -1]],
    temporal["position"]
)

np.testing.assert_allclose(
    (xyz[windows[:, -1]] - xyz[windows[:, -2]]) / 0.04,
    temporal["velocity"],
    atol=1e-6,
    rtol=0
)

np.testing.assert_array_equal(
    episodes[windows[:, -1]],
    temporal["episode"]
)

np.testing.assert_array_equal(
    steps[windows[:, -1]],
    temporal["step"]
)

print("Temporal label alignment: PASSED", flush=True)

# Frozen ResNet18 encoder
weights = ResNet18_Weights.DEFAULT
encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()

transform = weights.transforms()

for target in ["gripper", "block"]:
    for level in [25, 50, 75, 100]:

        embeddings = np.empty(
            (len(steps), 512),
            dtype=np.float32
        )

        # Process images in batches
        for start in range(0, len(steps), 32):
            tensors = []

            end = min(start + 32, len(steps))

            for i in range(start, end):
                episode = str(episodes[i])
                step = int(steps[i])

                clean_path = (
                    camera_root / episode / "45_degree"
                    / f"step_{step:03d}.png"
                )

                occluded_path = (
                    occlusion_root / "45_degree"
                    / target / f"occ_{level}"
                    / episode / f"step_{step:03d}.png"
                )

                with Image.open(clean_path) as img:
                    clean = np.asarray(
                        img.convert("RGB")
                    ).copy()

                with Image.open(occluded_path) as img:
                    changed = np.asarray(
                        img.convert("RGB")
                    ).copy()

                assert changed.shape == clean.shape

                # Only blacked-out pixels may differ.
                # Detect an unexpected replay mismatch.
                invalid = (
                    (changed != clean) & (changed != 0)
                )

                if np.any(invalid):
                    raise RuntimeError(
                        "Images differ outside the occlusion: "
                        f"{occluded_path}"
                    )

                tensors.append(
                    transform(Image.fromarray(changed))
                )

            batch = torch.stack(tensors)

            with torch.inference_mode():
                features = encoder(batch).numpy()

            embeddings[start:end] = features

        # Four consecutive frames per prediction
        inputs = embeddings[windows].reshape(
            len(windows), 2048
        )

        destination = (
            output / f"{target}_{level}.npz"
        )

        np.savez_compressed(
            destination,
            features=inputs,
            position=temporal["position"],
            velocity=temporal["velocity"],
            episode=temporal["episode"],
            step=temporal["step"]
        )

        print(
            f"{target:8s} | {level:3d}% | "
            f"{len(inputs)} sequences | "
            "Image alignment: PASSED",
            flush=True
        )

print("\nAll occlusion features saved.")
