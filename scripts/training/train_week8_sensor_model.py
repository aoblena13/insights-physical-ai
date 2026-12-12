
"""Week 8 Experiment 7: train video-only and video+IMU models."""

from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path("results/week8/sensor_sampling")
VIDEO = ROOT / "video_features"
ALIGNED = ROOT / "aligned"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

RATES = [100, 50, 25, 10, 5, 1]
EPOCHS = 60
BATCH_SIZE = 64
PATIENCE = 8
SEED = 42

torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))
rng = np.random.default_rng(SEED)


# ---------------------------------------------------
# LOAD VIDEO, LABELS, AND SENSOR DATA
# ---------------------------------------------------

def load_split(split):

    with np.load(VIDEO / f"{split}_temporal.npz") as data:
        video = data["features"].astype(np.float32)
        position = data["position"].astype(np.float32)
        velocity = data["velocity"].astype(np.float32)
        episodes = data["episode"].copy()
        steps = data["step"].copy()

    labels = np.concatenate(
        [position, velocity], axis=1
    )

    sensors = []

    for rate in RATES:

        with np.load(
            ALIGNED / f"{split}_{rate}hz.npz"
        ) as data:

            np.testing.assert_array_equal(
                data["episode"], episodes
            )

            np.testing.assert_array_equal(
                data["step"], steps
            )

            sensors.append(
                data["sensor"].astype(np.float32)
            )

    sensors = np.stack(sensors, axis=0)

    assert video.shape[1] == 2048
    assert labels.shape[1] == 6
    assert sensors.shape == (
        len(RATES), len(video), 13, 7
    )

    return video, labels, sensors


print("Loading aligned datasets...", flush=True)

X_train, Y_train, S_train = load_split("train")
X_val, Y_val, S_val = load_split("validation")

print("Training sequences:", len(X_train))
print("Validation sequences:", len(X_val))


# ---------------------------------------------------
# NORMALIZATION: TRAINING DATA ONLY
# ---------------------------------------------------

target_mean = Y_train.mean(axis=0)
target_std = np.maximum(
    Y_train.std(axis=0), 1e-6
)

Y_train_norm = (
    (Y_train - target_mean) / target_std
).astype(np.float32)

Y_val_norm = (
    (Y_val - target_mean) / target_std
).astype(np.float32)

# Sensor channels: ax, ay, az, gx, gy, gz.
# Calculate statistics from training data only.
sensor_values = S_train[..., :6].reshape(-1, 6)

sensor_mean = sensor_values.mean(axis=0)
sensor_std = np.maximum(
    sensor_values.std(axis=0), 1e-3
)

AGE_SCALE = 0.2


def normalize_sensors(raw):

    motion = (
        raw[..., :6] - sensor_mean
    ) / sensor_std

    # Limit extreme acceleration spikes.
    motion = np.clip(motion, -10, 10)

    # Preserve the age of each held measurement.
    age = raw[..., 6:7] / AGE_SCALE

    normalized = np.concatenate(
        [motion, age], axis=-1
    )

    return normalized.reshape(
        len(RATES), raw.shape[1], 91
    ).astype(np.float32)


S_train = normalize_sensors(S_train)
S_val = normalize_sensors(S_val)

assert np.isfinite(S_train).all()
assert np.isfinite(S_val).all()


# ---------------------------------------------------
# MODEL
# ---------------------------------------------------

class ReconstructionModel(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------
# VALIDATION LOSS
# ---------------------------------------------------

def calculate_loss(model, inputs, targets):

    model.eval()

    total = 0.0

    with torch.inference_mode():

        for start in range(
            0, len(inputs), 256
        ):

            end = start + 256

            x = torch.from_numpy(
                inputs[start:end]
            )

            y = torch.from_numpy(
                targets[start:end]
            )

            prediction = model(x)

            total += float(
                ((prediction - y) ** 2).sum()
            )

    return total / targets.size


# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

def train_model(name, use_sensor):

    input_size = 2048 + (
        91 if use_sensor else 0
    )

    model = ReconstructionModel(input_size)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_epoch = 0
    patience_count = 0

    checkpoint_path = (
        MODELS / f"{name}_model.pt"
    )

    print(f"\nTRAINING: {name.upper()}", flush=True)
    print("-------------------------------")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        permutation = rng.permutation(
            len(X_train)
        )

        for start in range(
            0, len(permutation), BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            inputs = X_train[indices]

            if use_sensor:

                # Randomly select one of the six
                # sensor rates for every example.
                rate_indices = rng.integers(
                    0, len(RATES), size=len(indices)
                )

                selected_sensors = S_train[
                    rate_indices, indices
                ]

                inputs = np.concatenate(
                    [inputs, selected_sensors],
                    axis=1
                )

            x = torch.from_numpy(inputs)

            y = torch.from_numpy(
                Y_train_norm[indices]
            )

            optimizer.zero_grad()

            prediction = model(x)

            loss = criterion(prediction, y)

            loss.backward()
            optimizer.step()

        # -------------------------------------------
        # VALIDATION
        # -------------------------------------------

        if use_sensor:

            losses = []

            for rate_index in range(len(RATES)):

                inputs = np.concatenate(
                    [
                        X_val,
                        S_val[rate_index]
                    ],
                    axis=1
                )

                losses.append(
                    calculate_loss(
                        model,
                        inputs,
                        Y_val_norm
                    )
                )

            val_loss = float(np.mean(losses))

        else:

            val_loss = calculate_loss(
                model,
                X_val,
                Y_val_norm
            )

        # -------------------------------------------
        # SAVE BEST CHECKPOINT
        # -------------------------------------------

        if val_loss < best_loss - 1e-6:

            best_loss = val_loss
            best_epoch = epoch
            patience_count = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),
                    "input_size": input_size,
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "sensor_mean": sensor_mean,
                    "sensor_std": sensor_std,
                    "age_scale": AGE_SCALE,
                    "rates": RATES,
                    "best_epoch": best_epoch,
                    "validation_loss": best_loss,
                },
                checkpoint_path
            )

        else:
            patience_count += 1

        if epoch == 1 or epoch % 5 == 0:

            print(
                f"Epoch {epoch:2d} | "
                f"Validation MSE: {val_loss:.5f}",
                flush=True
            )

        if patience_count >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}",
                flush=True
            )
            break

    print("Best epoch:", best_epoch)
    print("Best validation MSE:", round(best_loss, 6))
    print("Saved:", checkpoint_path)


# ---------------------------------------------------
# RUN TRAINING
# ---------------------------------------------------

train_model(
    "video_only",
    use_sensor=False
)

train_model(
    "video_imu",
    use_sensor=True
)

print("\nTRAINING COMPLETE")
print("Both models saved.")
print("Test set has not been used.")
