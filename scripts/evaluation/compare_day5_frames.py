
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Configuration
# -------------------------

VIDEO = "results/insights_day5.mp4"
REFERENCE_DIR = Path("results/reference_frames")
OUTPUT_DIR = Path("results/day5_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_FRAME = 65
CROP_X, CROP_Y = 52, 65
CROP_W, CROP_H = 480, 482

# -------------------------
# Verified step counters
# -------------------------

# Manually transcribed from our three contact sheets.
# Each number corresponds to one INSIGHTS video frame.

steps_1 = [
    1, 1, 2, 3, 4, 5, 6, 6, 7, 8,
    9, 10, 11, 11, 12, 13, 14, 14, 15, 16,
    17, 18, 19, 19, 20, 21, 22, 23, 23, 24,
    25, 26, 27, 28, 28, 29, 30, 31, 32, 33
]

steps_2 = [
    34, 34, 35, 36, 37, 38, 39, 39, 40, 41,
    42, 43, 44, 44, 45, 46, 47, 48, 49, 50,
    50, 53, 53, 53, 54, 54, 55, 56, 57, 58,
    59, 60, 60, 61, 62, 63, 64, 65, 65, 66
]

steps_3 = [
    67, 68, 69, 70, 71, 71, 72, 73, 74, 75,
    76, 76, 77, 78, 79, 80, 81, 82, 82, 83,
    84, 85, 86, 87, 87, 88, 89, 89, 90, 91,
    92, 93, 94, 95, 96, 96, 97, 98, 99, 100
]

observed_steps = steps_1 + steps_2 + steps_3

assert len(observed_steps) == 120

# -------------------------
# Build verified frame mapping
# -------------------------

# Use the first recorded frame showing each step.
step_to_frame = {}

for index, step in enumerate(observed_steps):
    frame_number = START_FRAME + index

    if step not in step_to_frame:
        step_to_frame[step] = frame_number

missing_steps = sorted(
    set(range(1, 101)) - set(step_to_frame)
)

print("Unique observed steps:", len(step_to_frame))
print("Missing steps:", missing_steps)

# -------------------------
# Read and compare frames
# -------------------------

video = cv2.VideoCapture(VIDEO)

if not video.isOpened():
    raise RuntimeError("Could not open INSIGHTS video")

results = []

for step, frame_number in sorted(step_to_frame.items()):

    reference_path = (
        REFERENCE_DIR / f"frame_{step:03d}.png"
    )

    reference = cv2.imread(str(reference_path))

    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()

    if reference is None or not success:
        raise RuntimeError(f"Cannot load step {step}")

    captured = frame[
        CROP_Y:CROP_Y + CROP_H,
        CROP_X:CROP_X + CROP_W
    ]

    captured = cv2.resize(
        captured, (480, 480)
    )

    # Mask counter area in both images.
    # Exclude it entirely from calculations.
    valid = np.ones((480, 480), dtype=bool)
    valid[0:50, 0:180] = False

    ref_pixels = reference[valid].astype(np.float32)
    cap_pixels = captured[valid].astype(np.float32)

    difference = ref_pixels - cap_pixels

    mae = np.mean(np.abs(difference))
    mse = np.mean(difference ** 2)

    psnr = (
        float("inf") if mse == 0
        else 10 * np.log10(255 ** 2 / mse)
    )

    results.append({
        "step": step,
        "reference_frame": step,
        "insights_frame": frame_number,
        "mae": mae,
        "psnr": psnr
    })

video.release()

# -------------------------
# Save results
# -------------------------

df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "image_quality_verified.csv"
df.to_csv(csv_path, index=False)

plt.figure(figsize=(10, 5))
plt.plot(df["step"], df["mae"])
plt.xlabel("Simulation Step")
plt.ylabel("Pixel MAE")
plt.title("Day 5: Verified Frame Image Differences")
plt.grid(True)
plt.tight_layout()

graph_path = OUTPUT_DIR / "image_quality_verified.png"
plt.savefig(graph_path, dpi=150)
plt.close()

# -------------------------
# Summary
# -------------------------

print("\nDAY 5 VERIFIED RESULTS")
print("-----------------------------")
print("Expected steps: 100")
print("Observed unique steps:", len(step_to_frame))
print("Missing steps:", missing_steps)
print("Compared pairs:", len(df))
print(f"Average MAE: {df['mae'].mean():.3f}")
print(f"Median MAE: {df['mae'].median():.3f}")
print(f"Average PSNR: {df['psnr'].mean():.2f} dB")

print("\nSaved:", csv_path)
print("Saved:", graph_path)
