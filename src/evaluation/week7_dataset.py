
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights


class RobotImageDataset(Dataset):

    def __init__(self, split):
        summary = pd.read_csv(
            "results/week7/dataset_image_summary.csv"
        )

        # Only use episodes from the requested split
        files = summary.loc[
            summary["split"] == split, "label_csv"
        ]

        # Combine the labels into one table
        self.rows = pd.concat(
            [pd.read_csv(path) for path in files],
            ignore_index=True
        )

        self.preprocess = ResNet18_Weights.DEFAULT.transforms()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]

        # Load and prepare the image
        with Image.open(row["image_path"]) as img:
            image = self.preprocess(img.convert("RGB"))

        # Load the matching ground-truth coordinates
        xyz = torch.tensor(
            [row["x"], row["y"], row["z"]],
            dtype=torch.float32
        )

        return image, xyz


# Test our dataset
if __name__ == "__main__":
    dataset = RobotImageDataset("train")

    image, xyz = dataset[0]

    print("Training examples:", len(dataset))
    print("Image shape:", image.shape)
    print("XYZ shape:", xyz.shape)
    print("Ground-truth XYZ:", xyz)
