
import cv2
import numpy as np
import pandas as pd

# Test three different parts of the recording
INSIGHTS_FRAMES = [89, 90, 91, 113, 114, 115, 159, 160, 161]

# Nearby reference states
REFERENCE_STEPS = [
    19, 20, 21, 22,
    39, 40, 41, 42,
    78, 79, 80, 81
]

video = cv2.VideoCapture("results/insights_day5.mp4")

if not video.isOpened():
    raise RuntimeError("Could not open INSIGHTS video")

# Exclude step counter
mask = np.ones((480, 480), dtype=bool)
mask[0:50, 0:180] = False

results = []

for frame_number in INSIGHTS_FRAMES:
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()

    if not success:
        raise RuntimeError(f"Cannot read frame {frame_number}")

    captured = frame[65:547, 52:532].copy()
    captured = cv2.resize(captured, (480, 480))

    for step in REFERENCE_STEPS:
        reference = cv2.imread(
            f"results/reference_frames/frame_{step:03d}.png"
        )

        if reference is None:
            raise RuntimeError(f"Missing reference step {step}")

        difference = (
            reference[mask].astype(np.float32)
            - captured[mask].astype(np.float32)
        )

        mae = np.mean(np.abs(difference))

        results.append({
            "insights_frame": frame_number,
            "reference_step": step,
            "mae": mae
        })

video.release()

df = pd.DataFrame(results)

# Display results as a comparison table
table = df.pivot(
    index="insights_frame",
    columns="reference_step",
    values="mae"
)

print("\nSTEP 53 ALIGNMENT TEST")
print("--------------------------")
print(table.round(3).to_string())

print("\nBEST MATCH FOR EACH FRAME")

for frame_number in INSIGHTS_FRAMES:
    subset = df[df["insights_frame"] == frame_number]
    best = subset.loc[subset["mae"].idxmin()]

    print(
        f"INSIGHTS frame {frame_number}: "
        f"Reference Step {int(best['reference_step'])}, "
        f"MAE = {best['mae']:.3f}"
    )

df.to_csv(
    "results/day5_comparison/step53_alignment.csv",
    index=False
)
