"""Train a new RGB-only gripper estimator from Week 9 demonstrations.

Run from project root:
    python -m scripts.training.train_week9_vision_v2

The original Week 8 checkpoint is never modified.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SOURCE = Path("results/week9/day4")
OUT = Path("results/week9/day5/vision_v2")
CACHE = OUT / "feature_cache"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SEED = 42
DT = 0.04
EPOCHS = 50
PATIENCE = 8
BATCH_SIZE = 128

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))
rng = np.random.default_rng(SEED)


class ReconstructionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)


weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()
encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()


def load_or_extract_features(folder, count):
    cached = CACHE / f"{folder.name}.npz"
    if cached.exists():
        with np.load(cached) as data:
            features = data["features"].astype(np.float32)
        if features.shape == (count, 512):
            return features

    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {folder / 'video.mp4'}")

    chunks = []
    batch = []
    frame_count = 0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isclose(fps, 25.0, atol=0.1):
            raise RuntimeError(f"Unexpected video FPS: {folder.name} ({fps})")

        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            batch.append(transform(Image.fromarray(rgb)))
            frame_count += 1

            if len(batch) == 16:
                with torch.inference_mode():
                    chunks.append(encoder(torch.stack(batch)).numpy())
                batch.clear()

        if batch:
            with torch.inference_mode():
                chunks.append(encoder(torch.stack(batch)).numpy())

    finally:
        cap.release()

    if frame_count != count:
        raise RuntimeError(
            f"{folder.name}: {frame_count} frames vs {count} state rows"
        )

    features = np.concatenate(chunks).astype(np.float32)
    if features.shape != (count, 512):
        raise RuntimeError(f"Bad features for {folder.name}: {features.shape}")
    np.savez_compressed(cached, features=features)
    return features


def build_split(folders):
    X_parts, Y_parts, step_parts, episode_parts = [], [], [], []

    for i, folder in enumerate(folders, start=1):
        states = pd.read_csv(folder / "states.csv")
        position = states[
            ["observation_0", "observation_1", "observation_2"]
        ].to_numpy(dtype=np.float32)
        actions = np.load(folder / "actions.npy")

        if len(position) != len(actions) + 1 or len(position) < 4:
            raise RuntimeError(f"Invalid state/action counts: {folder.name}")

        features = load_or_extract_features(folder, len(position))
        t = np.arange(3, len(position))

        temporal = np.concatenate(
            [features[t - 3], features[t - 2],
             features[t - 1], features[t]],
            axis=1,
        )
        velocity = (position[t] - position[t - 1]) / DT
        labels = np.concatenate([position[t], velocity], axis=1)

        X_parts.append(temporal)
        Y_parts.append(labels)
        step_parts.append(t)
        episode_parts.extend([folder.name] * len(t))

        if i % 20 == 0 or i == len(folders):
            print(f"Prepared {i}/{len(folders)} episodes", flush=True)

    X = np.concatenate(X_parts).astype(np.float32)
    Y = np.concatenate(Y_parts).astype(np.float32)
    steps = np.concatenate(step_parts)
    episodes = np.asarray(episode_parts)
    assert X.shape == (len(Y), 2048)
    assert Y.shape == (len(X), 6)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    return X, Y, episodes, steps


def metrics(model, X, Y):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(X), 256):
            chunks.append(model(torch.from_numpy(X[start:start + 256])).numpy())
    pred = np.concatenate(chunks) * target_std + target_mean
    pos_rmse_cm = float(np.sqrt(np.mean(
        np.sum((pred[:, :3] - Y[:, :3]) ** 2, axis=1)
    )) * 100)
    vel_rmse_mps = float(np.sqrt(np.mean(
        np.sum((pred[:, 3:] - Y[:, 3:]) ** 2, axis=1)
    )))
    return pos_rmse_cm, vel_rmse_mps, pred


folders = sorted(SOURCE.glob("episode_*/"))
if len(folders) != 200:
    raise RuntimeError(f"Expected 200 demonstration episodes, found {len(folders)}")

permuted = rng.permutation(len(folders))
train_folders = [folders[i] for i in permuted[:160]]
val_folders = [folders[i] for i in permuted[160:180]]
test_folders = [folders[i] for i in permuted[180:]]

split_records = (
    [(f.name, "train") for f in train_folders]
    + [(f.name, "validation") for f in val_folders]
    + [(f.name, "test") for f in test_folders]
)
pd.DataFrame(split_records, columns=["episode", "split"]).to_csv(
    OUT / "episode_splits.csv", index=False
)

print("Building episode-disjoint training, validation, test data...", flush=True)
X_train, Y_train, _, _ = build_split(train_folders)
X_val, Y_val, _, _ = build_split(val_folders)
X_test, Y_test, test_episodes, test_steps = build_split(test_folders)

# Fit target normalization using training data only.
target_mean = Y_train.mean(axis=0)
target_std = np.maximum(Y_train.std(axis=0), 1e-6)
train_target = ((Y_train - target_mean) / target_std).astype(np.float32)
val_target = ((Y_val - target_mean) / target_std).astype(np.float32)

model = ReconstructionModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

best_val = float("inf")
bad_epochs = 0
checkpoint_path = OUT / "vision_model.pt"

print(f"\nSamples: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
print("Training RGB-only position + velocity model...", flush=True)

for epoch in range(1, EPOCHS + 1):
    model.train()
    order = rng.permutation(len(X_train))

    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        inputs = torch.from_numpy(X_train[indices])
        targets = torch.from_numpy(train_target[indices])
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        losses = []
        for start in range(0, len(X_val), 256):
            end = start + 256
            pred_norm = model(torch.from_numpy(X_val[start:end]))
            truth_norm = torch.from_numpy(val_target[start:end])
            losses.append(float(((pred_norm - truth_norm) ** 2).sum()))
        val_loss = sum(losses) / val_target.size

    if val_loss < best_val - 1e-6:
        best_val = val_loss
        bad_epochs = 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "target_mean": target_mean,
            "target_std": target_std,
            "input_size": 2048,
            "training_episodes": 160,
            "validation_episodes": 20,
            "test_episodes": 20,
            "best_epoch": epoch,
        }, checkpoint_path)
    else:
        bad_epochs += 1

    if epoch == 1 or epoch % 5 == 0:
        print(f"Epoch {epoch:02d} | validation MSE: {val_loss:.5f}", flush=True)
    if bad_epochs >= PATIENCE:
        print(f"Early stopping at epoch {epoch}")
        break

best = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
model.load_state_dict(best["model_state_dict"])

val_pos, val_vel, _ = metrics(model, X_val, Y_val)
test_pos, test_vel, test_pred = metrics(model, X_test, Y_test)

result = pd.DataFrame([{
    "split": "validation", "position_rmse_cm": val_pos,
    "velocity_rmse_mps": val_vel, "samples": len(X_val)
}, {
    "split": "test", "position_rmse_cm": test_pos,
    "velocity_rmse_mps": test_vel, "samples": len(X_test)
}])
result.to_csv(OUT / "evaluation.csv", index=False)

pd.DataFrame({
    "episode": test_episodes,
    "step": test_steps,
    "true_x": Y_test[:, 0], "true_y": Y_test[:, 1], "true_z": Y_test[:, 2],
    "estimated_x": test_pred[:, 0],
    "estimated_y": test_pred[:, 1],
    "estimated_z": test_pred[:, 2],
}).to_csv(OUT / "heldout_predictions.csv", index=False)

print("\nWEEK 9 IMPROVED VISION MODEL")
print("--------------------------------")
print("Best epoch:", best["best_epoch"])
print(result.round(4).to_string(index=False))
print("Saved:", checkpoint_path)
print("Old Week 8 model: unchanged")
print("NOTE: Held-out video accuracy does not guarantee closed-loop success.")
