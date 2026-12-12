
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

root = Path("results/week8/camera_angle")
data_folder = root / "temporal"
model_folder = root / "models"
model_folder.mkdir(parents=True, exist_ok=True)

views = ["original", "front", "45_degree", "side", "overhead"]

class TemporalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)


def load_data(view, split):
    data = np.load(data_folder / f"{view}_{split}.npz")

    x = data["features"].astype(np.float32)

    y = np.concatenate(
        [data["position"], data["velocity"]],
        axis=1
    ).astype(np.float32)

    return x, y


results = []

for view in views:
    # Reset seeds for a fair comparison
    torch.manual_seed(42)
    np.random.seed(42)

    train_x, train_y = load_data(view, "train")
    val_x, val_y = load_data(view, "validation")

    # Normalize using training targets only
    target_mean = train_y.mean(axis=0)
    target_std = np.maximum(train_y.std(axis=0), 1e-6)

    train_y_norm = (train_y - target_mean) / target_std
    val_y_norm = (val_y - target_mean) / target_std

    dataset = TensorDataset(
        torch.from_numpy(train_x),
        torch.from_numpy(train_y_norm)
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )

    val_features = torch.from_numpy(val_x)
    val_targets = torch.from_numpy(val_y_norm)

    model = TemporalMLP()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    best_position = None
    best_velocity = None
    wait = 0
    patience = 8

    print(f"\nTRAINING CAMERA: {view}", flush=True)

    for epoch in range(1, 61):
        model.train()

        for x, y in loader:
            optimizer.zero_grad()

            prediction = model(x)
            loss = loss_fn(prediction, y)

            loss.backward()
            optimizer.step()

        model.eval()

        with torch.inference_mode():
            prediction_norm = model(val_features)

            val_loss = loss_fn(
                prediction_norm, val_targets
            ).item()

            prediction = (
                prediction_norm.numpy() * target_std
                + target_mean
            )

            position_error = np.linalg.norm(
                prediction[:, :3] - val_y[:, :3],
                axis=1
            ).mean() * 100

            velocity_error = np.linalg.norm(
                prediction[:, 3:] - val_y[:, 3:],
                axis=1
            ).mean()

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_position = position_error
            best_velocity = velocity_error
            wait = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "epoch": epoch,
                    "view": view,
                    "validation_loss": val_loss
                },
                model_folder / f"{view}_model.pt"
            )
        else:
            wait += 1

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:02d} | "
                f"Val loss: {val_loss:.5f}",
                flush=True
            )

        if wait >= patience:
            print("Early stopping.", flush=True)
            break

    results.append({
        "camera": view,
        "best_epoch": best_epoch,
        "validation_loss": best_loss,
        "position_error_cm": best_position,
        "velocity_error_mps": best_velocity
    })

    print(
        f"BEST: Epoch {best_epoch} | "
        f"Position {best_position:.2f} cm | "
        f"Velocity {best_velocity:.3f} m/s",
        flush=True
    )

summary = pd.DataFrame(results)

summary.to_csv(
    root / "camera_training_results.csv",
    index=False
)

print("\nCAMERA TRAINING SUMMARY")
print(summary.round(4).to_string(index=False))
print("\nAll five models saved.")
