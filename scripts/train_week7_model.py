
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# Reproducible training
torch.manual_seed(42)

OUTPUT = Path("results/week7")
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001


# ==========================================
# PART 1: LOAD CACHED FEATURES
# ==========================================

def load_data(filename):
    with np.load(OUTPUT / filename) as data:
        features = torch.tensor(
            data["features"], dtype=torch.float32
        )
        xyz = torch.tensor(
            data["xyz"], dtype=torch.float32
        )

    assert features.ndim == 2 and features.shape[1] == 512
    assert xyz.shape == (len(features), 3)
    assert torch.isfinite(features).all()
    assert torch.isfinite(xyz).all()

    return TensorDataset(features, xyz)


train_dataset = load_data("train_features.npz")
val_dataset = load_data("validation_features.npz")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))


# ==========================================
# PART 2: BUILD REGRESSION NETWORK
# ==========================================

# Same regression architecture as week7_model.py
model = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Linear(128, 3)
)

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# PART 3: TRAIN AND VALIDATE
# ==========================================

best_val_loss = float("inf")
epochs_without_improvement = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):

    # TRAINING
    model.train()
    train_loss_total = 0

    for features, correct_xyz in train_loader:

        predictions = model(features)
        loss = loss_function(predictions, correct_xyz)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss_total += loss.item() * len(features)

    train_loss = train_loss_total / len(train_dataset)

    # VALIDATION
    model.eval()
    val_loss_total = 0
    val_distance_total = 0

    with torch.no_grad():
        for features, correct_xyz in val_loader:

            predictions = model(features)
            loss = loss_function(predictions, correct_xyz)

            val_loss_total += loss.item() * len(features)

            # Actual 3D position error in meters
            distances = torch.linalg.vector_norm(
                predictions - correct_xyz,
                dim=1
            )
            val_distance_total += distances.sum().item()

    val_loss = val_loss_total / len(val_dataset)
    val_mae = val_distance_total / len(val_dataset)

    history.append([
        epoch,
        train_loss,
        val_loss,
        val_mae
    ])

    print(
        f"Epoch {epoch:02d} | "
        f"Train loss: {train_loss:.6f} | "
        f"Val loss: {val_loss:.6f} | "
        f"Val position MAE: {val_mae:.5f} m",
        flush=True
    )

    # Save the model with the lowest validation loss
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_loss": val_loss,
                "encoder": "ResNet18_Weights.DEFAULT",
            },
            OUTPUT / "best_week7_model.pt"
        )

    else:
        epochs_without_improvement += 1

    # Stop if validation performance stops improving
    if epochs_without_improvement >= PATIENCE:
        print("Early stopping triggered.")
        break


# ==========================================
# PART 4: SAVE TRAINING HISTORY
# ==========================================

history_path = OUTPUT / "training_history.csv"

with open(history_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch",
        "training_loss",
        "validation_loss",
        "validation_position_mae_m"
    ])
    writer.writerows(history)

print("\nTRAINING COMPLETE")
print("Best validation loss:", best_val_loss)
print("Training history:", history_path)
print("Best model:", OUTPUT / "best_week7_model.pt")
