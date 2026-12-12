
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

OUTPUT = Path("results/week7")

# Load our untouched test dataset
with np.load(OUTPUT / "test_features.npz") as data:
    features = torch.tensor(
        data["features"], dtype=torch.float32
    )
    actual_xyz = torch.tensor(
        data["xyz"], dtype=torch.float32
    )

# Recreate the regression network
model = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Linear(128, 3)
)

# Load the best model saved during training
checkpoint = torch.load(
    OUTPUT / "best_week7_model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Predict XYZ without changing model parameters
with torch.inference_mode():
    predicted_xyz = model(features)

    # Mean squared error across XYZ coordinates
    test_loss = nn.functional.mse_loss(
        predicted_xyz, actual_xyz
    ).item()

    # 3D distance between predicted and actual position
    errors = torch.linalg.vector_norm(
        predicted_xyz - actual_xyz,
        dim=1
    )

    position_mae = errors.mean().item()
    position_rmse = torch.sqrt(
        torch.mean(errors ** 2)
    ).item()

# Display results
print("\nWEEK 7 - FINAL TEST RESULTS")
print("--------------------------------")
print("Best training epoch:", checkpoint["epoch"])
print("Test examples:", len(features))
print(f"Test MSE loss: {test_loss:.6f}")
print(f"Position MAE: {position_mae:.5f} m")
print(f"Position RMSE: {position_rmse:.5f} m")
print(f"Average error: {position_mae * 100:.2f} cm")

# Save final test results
results = {
    "best_epoch": int(checkpoint["epoch"]),
    "test_examples": len(features),
    "test_mse_loss": test_loss,
    "position_mae_m": position_mae,
    "position_rmse_m": position_rmse
}

with open(OUTPUT / "test_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved to:", OUTPUT / "test_results.json")
