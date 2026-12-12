from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from torch import nn

root = Path("results/week7")

# Find the first test image in the original feature order
summary = pd.read_csv(root / "dataset_image_summary.csv")
first = summary[summary["split"] == "test"].iloc[0]

labels = pd.read_csv(first["label_csv"])
image_path = Path(labels.iloc[0]["image_path"])

# Original cached feature
cached = np.load(root / "test_features.npz")["features"][0]

# Recreate the Week 7 image encoder
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.fc = nn.Identity()
model.eval()

transform = weights.transforms()

image = Image.open(image_path).convert("RGB")
x = transform(image).unsqueeze(0)

with torch.no_grad():
    generated = model(x).numpy()[0]

difference = np.max(np.abs(cached - generated))

print("Image:", image_path)
print("Original resolution:", image.size)
print("Maximum feature difference:", difference)
print("Alignment:", "PASSED" if np.allclose(
    cached, generated, atol=1e-4, rtol=1e-4
) else "FAILED")