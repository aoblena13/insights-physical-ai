
"""Week 8 Experiment 10: Pristine vs INSIGHTS reconstruction."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights


# --------------------------------------------------
# FILE PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path("results")
OUT = ROOT / "week8/insights_vs_pristine"

REFERENCE = ROOT / "reference_frames"
VIDEO = ROOT / "insights_benchmark_v2.mp4"

MAPPING = OUT / "v2_candidate_alignment.csv"
TRUTH = OUT / "benchmark_ground_truth.csv"

MODEL_PATH = (
    ROOT / "week8/camera_angle/models/original_model.pt"
)

DT = 0.04
OVERLAY_HEIGHT = 90
OVERLAY_WIDTH = 285

COLOR_SHIFT = np.array([0, 13, 7], dtype=np.float32)

OUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(
    min(4, torch.get_num_threads())
)


# --------------------------------------------------
# LOAD GROUND TRUTH
# --------------------------------------------------

truth = pd.read_csv(TRUTH).sort_values("step")

np.testing.assert_array_equal(
    truth["step"].to_numpy(),
    np.arange(1, 101)
)

xyz = truth[["x", "y", "z"]].to_numpy(
    dtype=np.float32
)

mapping = pd.read_csv(MAPPING)

selected = (
    mapping.sort_values("matching_mae")
    .drop_duplicates("matched_step")
    .sort_values("matched_step")
)

np.testing.assert_array_equal(
    selected["matched_step"].to_numpy(),
    np.arange(1, 101)
)

frame_indices = selected[
    "video_frame"
].to_numpy(dtype=np.int32)

assert np.all(np.diff(frame_indices) > 0)

print("Ground-truth steps: 100")
print("Matched INSIGHTS steps: 100")
print("Step alignment: PASSED")


# --------------------------------------------------
# LOAD MATCHED IMAGES
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

pristine_images = []
insights_images = []

try:
    for step, frame_number in enumerate(
        frame_indices, start=1
    ):

        pristine = cv2.imread(
            str(
                REFERENCE / f"frame_{step:03d}.png"
            )
        )

        if pristine is None:
            raise RuntimeError(
                f"Missing pristine step {step}"
            )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_number)
        )

        ok, recorded = cap.read()

        if not ok:
            raise RuntimeError(
                f"Cannot read INSIGHTS frame {frame_number}"
            )

        scene = recorded[20:678, 0:1152]

        scene = cv2.resize(
            scene,
            (480, 480),
            interpolation=cv2.INTER_AREA
        )

        if pristine.shape != scene.shape:
            raise RuntimeError(
                f"Shape mismatch at step {step}"
            )

        pristine_images.append(pristine)
        insights_images.append(scene)

finally:
    cap.release()

pristine_images = np.stack(pristine_images)
insights_images = np.stack(insights_images)

assert pristine_images.shape == (100, 480, 480, 3)
assert insights_images.shape == (100, 480, 480, 3)


# --------------------------------------------------
# PREPARE IMAGE CONDITIONS
# --------------------------------------------------

# Original, unmodified images
pristine_original = pristine_images.copy()
insights_raw = insights_images.copy()

# Both images with counter region masked
pristine_masked = pristine_images.copy()
insights_masked = insights_images.copy()

pristine_masked[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
] = 0

insights_masked[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
] = 0

# Replace INSIGHTS counter region with pristine pixels
insights_patched = insights_images.copy()

insights_patched[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
] = pristine_images[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
]

# Apply previously measured color correction (BGR)
insights_color_corrected = np.clip(
    insights_images.astype(np.float32) - COLOR_SHIFT,
    0,
    255
).astype(np.uint8)

# Apply both color correction and counter replacement
insights_color_patched = insights_color_corrected.copy()

insights_color_patched[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
] = pristine_images[
    :, :OVERLAY_HEIGHT, :OVERLAY_WIDTH
]


# --------------------------------------------------
# MEASURE IMAGE QUALITY
# --------------------------------------------------

valid_pixels = np.ones(
    (480, 480),
    dtype=bool
)

valid_pixels[
    :OVERLAY_HEIGHT, :OVERLAY_WIDTH
] = False

difference = np.abs(
    pristine_images.astype(np.float32)
    - insights_images.astype(np.float32)
)

visual_mae = float(
    difference[:, valid_pixels, :].mean()
)

visual_mse = float(
    np.mean(
        difference[:, valid_pixels, :] ** 2
    )
)

visual_psnr = (
    float("inf")
    if visual_mse == 0
    else float(
        10 * np.log10(255 ** 2 / visual_mse)
    )
)

print("\nMATCHED IMAGE QUALITY")
print("------------------------------")
print(f"Pixel MAE: {visual_mae:.4f}")
print(f"Pixel PSNR: {visual_psnr:.4f} dB")


# --------------------------------------------------
# LOAD RESNET18 FEATURE EXTRACTOR
# --------------------------------------------------

weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

encoder = resnet18(weights=weights)
encoder.fc = nn.Identity()
encoder.eval()


def extract_features(images):

    features = []

    for start in range(0, len(images), 16):

        batch_images = []

        for image in images[start:start + 16]:

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            batch_images.append(
                transform(Image.fromarray(rgb))
            )

        batch = torch.stack(batch_images)

        with torch.inference_mode():
            result = encoder(batch).numpy()

        features.append(
            result.astype(np.float32)
        )

    return np.concatenate(features)


# --------------------------------------------------
# EXTRACT FOUR-FRAME TEMPORAL FEATURES
# --------------------------------------------------

conditions = {
    "pristine_original": pristine_original,
    "insights_raw": insights_raw,
    "pristine_masked": pristine_masked,
    "insights_masked": insights_masked,
    "insights_patched": insights_patched,
    "insights_color_patched": insights_color_patched
}

print("\nExtracting image features...", flush=True)

feature_sets = {}

for name, images in conditions.items():

    features = extract_features(images)

    assert features.shape == (100, 512)

    t = np.arange(3, 100)

    temporal = np.concatenate(
        [
            features[t - 3],
            features[t - 2],
            features[t - 1],
            features[t]
        ],
        axis=1
    )

    assert temporal.shape == (97, 2048)

    feature_sets[name] = temporal

    print(
        f"{name}: {len(temporal)} sequences",
        flush=True
    )


# --------------------------------------------------
# LOAD TRAINED RECONSTRUCTION MODEL
# --------------------------------------------------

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


checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model = TemporalMLP()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

target_mean = np.asarray(
    checkpoint["target_mean"],
    dtype=np.float32
)

target_std = np.asarray(
    checkpoint["target_std"],
    dtype=np.float32
)


# --------------------------------------------------
# PREPARE TRUE POSITION, VELOCITY, ACCELERATION
# --------------------------------------------------

t = np.arange(3, 100)

true_position = xyz[t]

true_velocity = (
    xyz[t] - xyz[t - 1]
) / DT

true_acceleration = (
    true_velocity[1:]
    - true_velocity[:-1]
) / DT


# --------------------------------------------------
# RECONSTRUCTION EVALUATION
# --------------------------------------------------

def evaluate(features):

    with torch.inference_mode():

        predictions = model(
            torch.from_numpy(features)
        ).numpy()

    predictions = (
        predictions * target_std
        + target_mean
    )

    predicted_position = predictions[:, :3]
    predicted_velocity = predictions[:, 3:]

    predicted_acceleration = (
        predicted_velocity[1:]
        - predicted_velocity[:-1]
    ) / DT

    # 3D Euclidean error for each sample
    position_error = np.linalg.norm(
        predicted_position - true_position,
        axis=1
    )

    velocity_error = np.linalg.norm(
        predicted_velocity - true_velocity,
        axis=1
    )

    acceleration_error = np.linalg.norm(
        predicted_acceleration - true_acceleration,
        axis=1
    )

    # Mean 3D Euclidean errors
    position_mean = position_error.mean() * 100
    velocity_mean = velocity_error.mean()
    acceleration_mean = acceleration_error.mean()

    # True 3D vector RMSE
    position_rmse = (
        np.sqrt(np.mean(position_error ** 2)) * 100
    )

    velocity_rmse = np.sqrt(
        np.mean(velocity_error ** 2)
    )

    acceleration_rmse = np.sqrt(
        np.mean(acceleration_error ** 2)
    )

    failure_rate = (
        np.mean(position_error > 0.05) * 100
    )

    return {
        "position_mean_cm": float(position_mean),
        "velocity_mean_mps": float(velocity_mean),
        "acceleration_mean_mps2": float(acceleration_mean),
        "position_rmse_cm": float(position_rmse),
        "velocity_rmse_mps": float(velocity_rmse),
        "acceleration_rmse_mps2": float(acceleration_rmse),
        "failure_rate_pct": float(failure_rate)
    }


# --------------------------------------------------
# EVALUATE ALL SIX CONDITIONS
# --------------------------------------------------

results = []

for name, features in feature_sets.items():

    metrics = evaluate(features)

    results.append({
        "condition": name,
        **metrics
    })

df = pd.DataFrame(results)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_file = OUT / "reconstruction_results.csv"

df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# PRINT MEAN ERROR RESULTS
# --------------------------------------------------

print("\nEXPERIMENT 10 - MEAN ERRORS")
print("--------------------------------------")

mean_columns = [
    "condition",
    "position_mean_cm",
    "velocity_mean_mps",
    "acceleration_mean_mps2"
]

print(
    df[mean_columns].round(4).to_string(index=False)
)


# --------------------------------------------------
# PRINT RMSE RESULTS
# --------------------------------------------------

print("\nEXPERIMENT 10 - RMSE RESULTS")
print("--------------------------------------")

rmse_columns = [
    "condition",
    "position_rmse_cm",
    "velocity_rmse_mps",
    "acceleration_rmse_mps2"
]

print(
    df[rmse_columns].round(4).to_string(index=False)
)


# --------------------------------------------------
# COMPARE INSIGHTS CONDITIONS TO PRISTINE
# --------------------------------------------------

baseline = df.loc[
    df["condition"] == "pristine_original"
].iloc[0]

print("\nRMSE DIFFERENCE RELATIVE TO PRISTINE")
print("--------------------------------------")

for name in [
    "insights_raw",
    "insights_patched",
    "insights_color_patched"
]:

    result = df.loc[
        df["condition"] == name
    ].iloc[0]

    print(f"\n{name}")

    for metric in [
        "position_rmse_cm",
        "velocity_rmse_mps",
        "acceleration_rmse_mps2"
    ]:

        delta = result[metric] - baseline[metric]

        print(
            f"  {metric}: {delta:+.4f}"
        )


print("\nEvaluation complete.")
print("Reconstruction sequences: 97")
print("Acceleration pairs: 96")
print("Saved:", output_file)
print("Orientation error: Not measured")
