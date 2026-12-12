"""Week 9: train an action-assisted gripper estimator (Vision V3).

Run in the project root, from Miniforge Prompt:
    python -m scripts.training.train_week9_vision_v3

Uses exactly the Week 9 V2 episode split and cached ResNet18 features.
Model inputs: four RGB frame embeddings (2048 features) plus the three
executed actions between those frames (3 x 4 = 12 values).
No future actions, ground-truth pose, or simulator state are model inputs.
The existing V2 model and all earlier results remain untouched.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

SOURCE = Path("results/week9/day4")
V2 = Path("results/week9/day5/vision_v2")
FEATURE_CACHE = V2 / "feature_cache"
V3 = Path("results/week9/day5/vision_v3")
V3.mkdir(parents=True, exist_ok=True)

SEED = 42
DT = 0.04
BATCH_SIZE = 128
DEFAULT_EPOCHS = 40
PATIENCE = 8
LEARNING_RATE = 0.0002

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))
rng = np.random.default_rng(SEED)


class ReconstructionModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.net(x)


def read_splits():
    splits = pd.read_csv(V2 / "episode_splits.csv")
    if set(splits.columns) != {"episode", "split"}:
        raise ValueError("Unexpected columns in V2 episode_splits.csv")
    if len(splits) != 200 or splits["episode"].duplicated().any():
        raise ValueError("Expected 200 unique episode names in V2 split file")
    expected = {"train": 160, "validation": 20, "test": 20}
    if splits["split"].value_counts().to_dict() != expected:
        raise ValueError("V2 episode split is not 160/20/20")
    return splits


def load_split(splits, split):
    video_parts, action_parts, label_parts = [], [], []
    example_episodes = []
    example_steps = []
    folders = splits.loc[splits["split"] == split, "episode"].tolist()

    for number, episode in enumerate(folders, 1):
        folder = SOURCE / episode
        states = pd.read_csv(folder / "states.csv")
        positions = states[
            ["observation_0", "observation_1", "observation_2"]
        ].to_numpy(dtype=np.float32)
        actions = np.load(folder / "actions.npy").astype(np.float32)

        if actions.ndim != 2 or actions.shape != (len(positions) - 1, 4):
            raise ValueError(f"Action/state mismatch for {episode}")
        if len(positions) < 4:
            raise ValueError(f"Too few states in {episode}")

        cache_file = FEATURE_CACHE / f"{episode}.npz"
        if not cache_file.exists():
            raise FileNotFoundError(
                f"Missing {cache_file}. Run train_week9_vision_v2 first."
            )
        with np.load(cache_file) as data:
            frame_features = data["features"].astype(np.float32)
        if frame_features.shape != (len(positions), 512):
            raise ValueError(f"Incorrect V2 feature cache: {episode}")

        # Sample t represents the state AFTER executing action t-1.
        # Video frames are t-3, t-2, t-1, t.
        # Only their three intervening executed actions are supplied.
        t = np.arange(3, len(positions))
        video = np.concatenate(
            [frame_features[t - 3], frame_features[t - 2],
             frame_features[t - 1], frame_features[t]],
            axis=1,
        )
        past_actions = np.stack(
            [actions[t - 3], actions[t - 2], actions[t - 1]],
            axis=1,
        )  # (samples, 3, 4)
        velocity = (positions[t] - positions[t - 1]) / DT
        labels = np.concatenate([positions[t], velocity], axis=1)

        video_parts.append(video)
        action_parts.append(past_actions)
        label_parts.append(labels)
        example_episodes.extend([episode] * len(t))
        example_steps.extend(t.tolist())

        if number % 20 == 0 or number == len(folders):
            print(f"{split}: {number}/{len(folders)} episodes", flush=True)

    V = np.concatenate(video_parts).astype(np.float32)
    A = np.concatenate(action_parts).astype(np.float32)
    Y = np.concatenate(label_parts).astype(np.float32)
    if V.shape != (len(Y), 2048) or A.shape != (len(Y), 3, 4):
        raise ValueError("Video/action sample shapes are incorrect")
    if not (np.isfinite(V).all() and np.isfinite(A).all() and np.isfinite(Y).all()):
        raise ValueError("Non-finite dataset values")
    return V, A, Y, np.asarray(example_episodes), np.asarray(example_steps)


def make_inputs(video, action_window, action_mean, action_std):
    normalized = ((action_window - action_mean) / action_std).reshape(-1, 12)
    inputs = np.concatenate([video, normalized], axis=1).astype(np.float32)
    if inputs.shape[1] != 2060 or not np.isfinite(inputs).all():
        raise ValueError("Invalid V3 inputs")
    return inputs


def predict(model, inputs, target_mean, target_std):
    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), 256):
            outputs.append(
                model(torch.from_numpy(inputs[start:start + 256])).numpy()
            )
    return np.concatenate(outputs) * target_std + target_mean


def rmse_metrics(prediction, truth):
    pos = np.sqrt(np.mean(np.sum((prediction[:, :3] - truth[:, :3]) ** 2, axis=1))) * 100
    vel = np.sqrt(np.mean(np.sum((prediction[:, 3:] - truth[:, 3:]) ** 2, axis=1)))
    return float(pos), float(vel)


def validation_loss(model, X, Y):
    model.eval()
    squared_sum = 0.0
    with torch.inference_mode():
        for start in range(0, len(X), 256):
            x = torch.from_numpy(X[start:start + 256])
            y = torch.from_numpy(Y[start:start + 256])
            squared_sum += float(((model(x) - y) ** 2).sum())
    return squared_sum / Y.size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")

    print("Loading the SAME 160/20/20 episode split as V2...", flush=True)
    splits = read_splits()
    train_video, train_actions, train_y, _, _ = load_split(splits, "train")
    val_video, val_actions, val_y, _, _ = load_split(splits, "validation")
    test_video, test_actions, test_y, test_eps, test_steps = load_split(splits, "test")

    print(f"Samples: train={len(train_y)}, val={len(val_y)}, test={len(test_y)}")

    # Fit action normalization only on training episodes.
    action_mean = train_actions.reshape(-1, 4).mean(axis=0)
    action_std = np.maximum(train_actions.reshape(-1, 4).std(axis=0), 1e-3)
    train_x = make_inputs(train_video, train_actions, action_mean, action_std)
    val_x = make_inputs(val_video, val_actions, action_mean, action_std)
    test_x = make_inputs(test_video, test_actions, action_mean, action_std)

    v2_checkpoint = torch.load(
        V2 / "vision_model.pt", map_location="cpu", weights_only=False
    )
    target_mean = np.asarray(v2_checkpoint["target_mean"], dtype=np.float32)
    target_std = np.asarray(v2_checkpoint["target_std"], dtype=np.float32)
    train_y_norm = ((train_y - target_mean) / target_std).astype(np.float32)
    val_y_norm = ((val_y - target_mean) / target_std).astype(np.float32)

    v2_model = ReconstructionModel(2048)
    v2_model.load_state_dict(v2_checkpoint["model_state_dict"])
    v3_model = ReconstructionModel(2060)
    # Initialize V3 to behave EXACTLY like V2 at the start: extra action
    # weights are zero. Then train them jointly with the visual weights.
    with torch.no_grad():
        v3_model.net[0].weight[:, :2048].copy_(v2_model.net[0].weight)
        v3_model.net[0].weight[:, 2048:].zero_()
        v3_model.net[0].bias.copy_(v2_model.net[0].bias)
        for index in (2, 4):
            v3_model.net[index].load_state_dict(v2_model.net[index].state_dict())

    optimizer = torch.optim.Adam(v3_model.parameters(), lr=LEARNING_RATE)
    best_val = validation_loss(v3_model, val_x, val_y_norm)
    best_epoch = 0
    bad_epochs = 0
    checkpoint_path = V3 / "vision_actions_model.pt"

    def save_checkpoint(epoch, loss):
        torch.save({
            "model_state_dict": v3_model.state_dict(),
            "input_size": 2060,
            "video_features": 2048,
            "action_history_length": 3,
            "action_mean": action_mean.astype(np.float32),
            "action_std": action_std.astype(np.float32),
            "target_mean": target_mean,
            "target_std": target_std,
            "best_epoch": epoch,
            "validation_loss": float(loss),
            "seed": SEED,
            "dt": DT,
            "base_model": str(V2 / "vision_model.pt"),
        }, checkpoint_path)

    save_checkpoint(0, best_val)
    print(f"\nInitial V2-equivalent validation MSE: {best_val:.5f}")
    print("Training action-assisted V3, without changing V2...", flush=True)

    for epoch in range(1, args.epochs + 1):
        v3_model.train()
        order = rng.permutation(len(train_x))
        for start in range(0, len(order), BATCH_SIZE):
            ids = order[start:start + BATCH_SIZE]
            inputs = torch.from_numpy(train_x[ids])
            targets = torch.from_numpy(train_y_norm[ids])
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(v3_model(inputs), targets)
            loss.backward()
            optimizer.step()

        val_loss = validation_loss(v3_model, val_x, val_y_norm)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(epoch, val_loss)
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:02d} | validation MSE: {val_loss:.5f}", flush=True)
        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

    best = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    v3_model.load_state_dict(best["model_state_dict"])
    val_pred = predict(v3_model, val_x, target_mean, target_std)
    test_pred = predict(v3_model, test_x, target_mean, target_std)
    baseline_pred = predict(v2_model, test_video, target_mean, target_std)

    v2_pos, v2_vel = rmse_metrics(baseline_pred, test_y)
    v3_val_pos, v3_val_vel = rmse_metrics(val_pred, val_y)
    v3_pos, v3_vel = rmse_metrics(test_pred, test_y)

    result = pd.DataFrame([
        {"model": "V2 RGB only", "split": "test", "position_rmse_cm": v2_pos,
         "velocity_rmse_mps": v2_vel, "samples": len(test_y)},
        {"model": "V3 RGB + Actions", "split": "validation", "position_rmse_cm": v3_val_pos,
         "velocity_rmse_mps": v3_val_vel, "samples": len(val_y)},
        {"model": "V3 RGB + Actions", "split": "test", "position_rmse_cm": v3_pos,
         "velocity_rmse_mps": v3_vel, "samples": len(test_y)},
    ])
    result.to_csv(V3 / "evaluation.csv", index=False)
    pd.DataFrame({
        "episode": test_eps, "step": test_steps,
        "true_x": test_y[:, 0], "true_y": test_y[:, 1], "true_z": test_y[:, 2],
        "estimated_x": test_pred[:, 0],
        "estimated_y": test_pred[:, 1],
        "estimated_z": test_pred[:, 2],
    }).to_csv(V3 / "heldout_predictions.csv", index=False)

    print("\nWEEK 9 ACTION-ASSISTED VISION V3")
    print("--------------------------------")
    print("Best epoch:", best["best_epoch"])
    print(result.round(4).to_string(index=False))
    print("Saved:", checkpoint_path)
    print("V2 remains unchanged. Test episodes are identical for V2 and V3.")
    print("NOTE: Better held-out RMSE does not guarantee better robot-control success.")


if __name__ == "__main__":
    main()
