from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

root = Path("results/week8")
folder = root / "compression"

# Same test moments as Experiments 1 and 2
data = np.load(root / "test_25fps.npz")

episodes = data["episode"]
source_steps = data["source_steps"]

assert source_steps.shape == (162, 4)

weights = ResNet18_Weights.DEFAULT
encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()

transform = weights.transforms()

for crf in [18, 24, 30, 36, 42]:

    features = np.zeros((162, 2048), dtype=np.float32)

    for episode in np.unique(episodes):

        indices = np.where(episodes == episode)[0]

        # Only decode frames needed by our test sequences
        needed = sorted(set(
            source_steps[indices].flatten().tolist()
        ))

        video = folder / f"{episode}_crf{crf}.mp4"

        cap = cv2.VideoCapture(str(video))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video}")

        assert abs(cap.get(cv2.CAP_PROP_FPS) - 25) < 0.01
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 480
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480

        decoded = {}
        frame_number = 0

        while frame_number <= needed[-1]:

            success, frame = cap.read()

            if not success:
                raise RuntimeError(
                    f"Missing decoded frame {frame_number}: {video}"
                )

            if frame_number in needed:
                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )
                decoded[frame_number] = Image.fromarray(rgb)

            frame_number += 1

        cap.release()

        assert len(decoded) == len(needed)

        # Extract features from the decoded frames
        frame_features = {}

        for start in range(0, len(needed), 32):

            batch_steps = needed[start:start + 32]

            batch = torch.stack([
                transform(decoded[s])
                for s in batch_steps
            ])

            with torch.inference_mode():
                output = encoder(batch).numpy()

            for step, feature in zip(batch_steps, output):
                frame_features[step] = feature

        # Reconstruct each four-frame sequence
        for i in indices:

            features[i] = np.concatenate([
                frame_features[int(s)]
                for s in source_steps[i]
            ])

    output_path = folder / f"features_crf{crf}.npz"

    np.savez_compressed(
        output_path,
        features=features,
        position=data["position"],
        velocity=data["velocity"],
        episode=episodes,
        step=data["step"]
    )

    print(
        f"CRF {crf} | "
        f"Sequences: {len(features)} | "
        f"Shape: {features.shape} | "
        "Saved"
    )

print("\nAll compression feature datasets created.")