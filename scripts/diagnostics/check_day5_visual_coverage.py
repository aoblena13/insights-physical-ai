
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
END_FRAME = 184

CROP_X, CROP_Y = 52, 65
CROP_W, CROP_H = 480, 482

# -------------------------
# Prepare images for matching
# -------------------------

def prepare(frame):
    frame = cv2.resize(frame, (480, 480))

    # Ignore the step counter in both videos
    frame = frame.copy()
    frame[0:50, 0:180] = 0

    # Compare smaller grayscale images
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (120, 120)).astype(np.float32)

# Exclude counter pixels from the comparison
mask = np.ones((480, 480), dtype=np.uint8)
mask[0:50, 0:180] = 0
small_mask = cv2.resize(
    mask, (120, 120),
    interpolation=cv2.INTER_NEAREST
).astype(bool)

# -------------------------
# Load reference frames
# -------------------------

references = []

for step in range(1, 101):
    path = REFERENCE_DIR / f"frame_{step:03d}.png"
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Missing: {path}")

    references.append(prepare(image))

print("Loaded 100 reference frames")

# -------------------------
# Load INSIGHTS frames
# -------------------------

video = cv2.VideoCapture(VIDEO)

if not video.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

captured = []

for frame_number in range(START_FRAME, END_FRAME + 1):
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()

    if not success:
        raise RuntimeError(f"Cannot read frame {frame_number}")

    crop = frame[
        CROP_Y:CROP_Y+CROP_H,
        CROP_X:CROP_X+CROP_W
    ]

    captured.append(prepare(crop))

video.release()

print("Loaded 120 INSIGHTS frames")

# -------------------------
# Compare all frame pairs
# -------------------------

cost = np.zeros((len(captured), len(references)))

for i, image in enumerate(captured):
    for j, reference in enumerate(references):
        cost[i, j] = np.mean(
            np.abs(image[small_mask] - reference[small_mask])
        )

# -------------------------
# Chronological alignment
# -------------------------

# A simulation step may appear more than once.
# Steps must not go backward in time.
# Steps may be skipped if no matching frame exists.

n_frames, n_steps = cost.shape

dp = np.full((n_frames, n_steps), np.inf)
previous = np.full((n_frames, n_steps), -1, dtype=int)

dp[0, 0] = cost[0, 0]

for i in range(1, n_frames):
    best_cost = np.inf
    best_step = -1

    for j in range(n_steps):
        if dp[i-1, j] < best_cost:
            best_cost = dp[i-1, j]
            best_step = j

        dp[i, j] = best_cost + cost[i, j]
        previous[i, j] = best_step

# Backtrack from final reference step
matches = np.zeros(n_frames, dtype=int)
matches[-1] = n_steps - 1

for i in range(n_frames - 1, 0, -1):
    matches[i-1] = previous[i, matches[i]]

# Convert zero-based indices to step numbers
matched_steps = matches + 1

# -------------------------
# Analyze coverage
# -------------------------

unique_steps = set(matched_steps)

missing = sorted(
    set(range(1, 101)) - unique_steps
)

results = pd.DataFrame({
    "insights_frame": range(START_FRAME, END_FRAME + 1),
    "matched_reference_step": matched_steps,
    "alignment_mae": [
        cost[i, matches[i]]
        for i in range(n_frames)
    ]
})

csv_path = OUTPUT_DIR / "visual_coverage.csv"
results.to_csv(csv_path, index=False)

# -------------------------
# Plot alignment
# -------------------------

plt.figure(figsize=(11, 5))

plt.plot(
    results["insights_frame"],
    results["matched_reference_step"],
    marker=".",
    markersize=3
)

plt.xlabel("INSIGHTS Video Frame")
plt.ylabel("Matched Reference Step")
plt.title("Day 5: Visual Frame Alignment")
plt.grid(True)
plt.tight_layout()

plot_path = OUTPUT_DIR / "visual_coverage.png"
plt.savefig(plot_path, dpi=150)
plt.close()

# -------------------------
# Print results
# -------------------------

print("\nDAY 5 VISUAL COVERAGE")
print("--------------------------")
print("Reference steps:", n_steps)
print("INSIGHTS frames:", n_frames)
print("Estimated unique visual steps:", len(unique_steps))
print("Estimated missing visual steps:", missing)

print("\nFRAMES AROUND STEP 53")
print("--------------------------")

subset = results[
    results["insights_frame"].between(120, 132)
]

print(subset.to_string(index=False))

print("\nSaved:", csv_path)
print("Saved:", plot_path)
