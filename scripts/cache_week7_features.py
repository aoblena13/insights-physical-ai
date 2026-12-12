
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from src.evaluation.week7_dataset import RobotImageDataset

# Load pretrained vision encoder
encoder = resnet18(weights=ResNet18_Weights.DEFAULT)

# Remove its original classification layer
# so it outputs 512 visual features
encoder.fc = nn.Identity()

# Freeze the encoder
for parameter in encoder.parameters():
    parameter.requires_grad = False

encoder.eval()

# Load our training examples
dataset = RobotImageDataset("test")

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

all_features = []
all_xyz = []

# Extract features without training ResNet
with torch.inference_mode():
    for batch_num, (images, xyz) in enumerate(loader, start=1):
        features = encoder(images)

        all_features.append(features.numpy())
        all_xyz.append(xyz.numpy())

        if batch_num % 25 == 0:
            print(
                f"Processed {batch_num}/{len(loader)} batches",
                flush=True
            )

# Combine all batches
features = np.concatenate(all_features)
labels = np.concatenate(all_xyz)

# Save extracted data
output = Path("results/week7/test_features.npz")

np.savez_compressed(
    output,
    features=features,
    xyz=labels
)

print("\nFEATURE EXTRACTION COMPLETE")
print("Feature matrix:", features.shape)
print("XYZ labels:", labels.shape)
print("Saved to:", output)
