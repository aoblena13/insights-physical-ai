
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

REFERENCE_DIR = Path("results/reference_frames")
VIDEO = "results/insights_day5.mp4"
OUTPUT = Path("results/day5_comparison")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Ignore the step-counter area
mask = np.ones((480, 480), dtype=bool)
mask[0:50, 0:180] = False

def prepare(image):
    image = cv2.resize(image, (480, 480))
    return image[mask].astype(np.float32)

# Load 100 reference frames
references = []

for step in range(1, 101):
    image = cv2.imread(
        str(REFERENCE_DIR / f"frame_{step:03d}.png")
    )

    if image is None:
        raise RuntimeError(f"Missing reference step {step}")

    references.append(prepare(image))

# Open INSIGHTS video
video = cv2.VideoCapture(VIDEO)

if not video.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

results = []

# Independently find the closest reference for each frame
for frame_number in range(65, 185):
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()

    if not success:
        raise RuntimeError(f"Cannot read frame {frame_number}")

    crop = frame[65:547, 52:532]
    captured = prepare(crop)

    errors = [
        np.mean(np.abs(captured - ref))
        for ref in references
    ]

    ranking = np.argsort(errors)

    best = int(ranking[0]) + 1
    second = int(ranking[1]) + 1

    results.append({
        "insights_frame": frame_number,
        "best_step": best,
        "second_best_step": second,
        "best_mae": errors[best - 1],
        "margin": errors[second - 1] - errors[best - 1]
    })

video.release()

df = pd.DataFrame(results)

# Count observed states
unique_steps = set(df["best_step"])
missing = sorted(set(range(1, 101)) - unique_steps)

# Check chronological consistency
backward = df[
    df["best_step"].diff().fillna(0) < 0
]

jumps = df[
    df["best_step"].diff().fillna(0) > 1
]

# Save independent results
path = OUTPUT / "visual_coverage_validation.csv"
df.to_csv(path, index=False)

print("\nDAY 5 INDEPENDENT VALIDATION")
print("--------------------------------")
print("INSIGHTS frames analyzed:", len(df))
print("Unique visual steps:", len(unique_steps))
print("Missing visual steps:", missing)
print("Backward transitions:", len(backward))
print("Forward jumps:", len(jumps))
print("Average match margin:", round(df["margin"].mean(), 3))

print("\nFRAMES 124-130")
print(
    df[df["insights_frame"].between(124, 130)]
    .to_string(index=False)
)

print("\nSaved:", path)
