
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Configuration
# -------------------------

STEP = 52

OUTPUT_DIR = Path("results/day5_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Find matching frame
# -------------------------

df = pd.read_csv(
    OUTPUT_DIR / "image_quality.csv"
)

row = df[df["step"] == STEP].iloc[0]

insights_frame_number = int(row["insights_frame"])

print("Reference step:", STEP)
print("Matched INSIGHTS frame:", insights_frame_number)

# -------------------------
# Load reference image
# -------------------------

reference = cv2.imread(
    f"results/reference_frames/frame_{STEP:03d}.png"
)

if reference is None:
    raise RuntimeError("Could not load reference image")

# -------------------------
# Load INSIGHTS frame
# -------------------------

video = cv2.VideoCapture("results/insights_day5.mp4")

video.set(
    cv2.CAP_PROP_POS_FRAMES,
    insights_frame_number
)

success, frame = video.read()
video.release()

if not success:
    raise RuntimeError("Could not read INSIGHTS frame")

# -------------------------
# Save original frame
# -------------------------

original_path = OUTPUT_DIR / "step52_original_insights.png"

cv2.imwrite(str(original_path), frame)

# -------------------------
# Crop simulator area
# -------------------------

x, y, w, h = 52, 65, 480, 482

captured = frame[y:y+h, x:x+w].copy()
captured = cv2.resize(captured, (480, 480))

# -------------------------
# Exclude step counter
# -------------------------

reference = reference.copy()

reference[0:50, 0:180] = 0
captured[0:50, 0:180] = 0

# -------------------------
# Calculate pixel difference
# -------------------------

difference = cv2.absdiff(reference, captured)

# Amplify difference for visibility
enhanced = np.clip(
    difference.astype(np.float32) * 5,
    0,
    255
).astype(np.uint8)

# -------------------------
# Display comparison
# -------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

images = [
    reference,
    captured,
    enhanced
]

titles = [
    f"Reference - Step {STEP}",
    f"INSIGHTS - Frame {insights_frame_number}",
    "Pixel Difference (5x)"
]

for ax, image, title in zip(axes, images, titles):
    ax.imshow(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

comparison_path = OUTPUT_DIR / "step52_inspection.png"

plt.savefig(comparison_path, dpi=150)
plt.close()

# -------------------------
# Results
# -------------------------

print("\nDAY 5 STEP INSPECTION")
print("-------------------------")
print("Reference step:", STEP)
print("INSIGHTS frame:", insights_frame_number)

print("\nSaved:")
print(original_path)
print(comparison_path)
