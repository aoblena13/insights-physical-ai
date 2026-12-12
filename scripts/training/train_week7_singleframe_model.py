from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)

root = Path("results/week7")


# Model: four image features -> position + velocity
class TemporalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)


def load_split(split):
    data = np.load(root / f"{split}_temporal.npz")

    x = data["features"][:, -512:].astype(np.float32)

    # First 3 targets: position
    # Last 3 targets: velocity
    y = np.concatenate(
        [data["position"], data["velocity"]],
        axis=1
    ).astype(np.float32)

    return x, y


train_x, train_y = load_split("train")
val_x, val_y = load_split("validation")

# Normalize targets using TRAINING data only.
# This balances position and velocity during training.
target_mean = train_y.mean(axis=0)
target_std = np.maximum(train_y.std(axis=0), 1e-6)

train_y_normal = (train_y - target_mean) / target_std
val_y_normal = (val_y - target_mean) / target_std

dataset = TensorDataset(
    torch.from_numpy(train_x),
    torch.from_numpy(train_y_normal)
)

loader = DataLoader(dataset, batch_size=64, shuffle=True)

val_features = torch.from_numpy(val_x)
val_targets = torch.from_numpy(val_y_normal)

model = TemporalMLP()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

best_loss = float("inf")
patience = 8
wait = 0

print("Training temporal model...")
print("Training sequences:", len(train_x))
print("Validation sequences:", len(val_x))

for epoch in range(1, 61):
    model.train()
    total_loss = 0

    for x, y in loader:
        optimizer.zero_grad()

        prediction = model(x)
        loss = loss_fn(prediction, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x)

    train_loss = total_loss / len(train_x)

    model.eval()

    with torch.no_grad():
        val_prediction = model(val_features)
        val_loss = loss_fn(
            val_prediction, val_targets
        ).item()

        # Convert predictions back to physical units
        prediction = val_prediction.numpy() * target_std + target_mean

        position_error = np.linalg.norm(
            prediction[:, :3] - val_y[:, :3],
            axis=1
        ).mean() * 100

        velocity_error = np.linalg.norm(
            prediction[:, 3:] - val_y[:, 3:],
            axis=1
        ).mean()

    print(
        f"Epoch {epoch:02d} | "
        f"Train loss: {train_loss:.5f} | "
        f"Val loss: {val_loss:.5f} | "
        f"Position: {position_error:.2f} cm | "
        f"Velocity: {velocity_error:.3f} m/s"
    )

    if val_loss < best_loss - 1e-6:
        best_loss = val_loss
        wait = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "target_mean": target_mean,
                "target_std": target_std,
                "validation_loss": val_loss
            },
            root / "best_week7_singleframe_model.pt"
        )
    else:
        wait += 1

    if wait >= patience:
        print("Early stopping.")
        break

print("\nBest model saved:")
print(root / "best_week7_temporal_model.pt")