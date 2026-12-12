
"""Visually verify INSIGHTS v2 frame alignment."""

from pathlib import Path
import cv2
import pandas as pd
import numpy as np

ROOT = Path("results/week8/insights_vs_pristine")

mapping = pd.read_csv(
    ROOT / "v2_candidate_alignment.csv"
)

video = cv2.VideoCapture(
    "results/insights_benchmark_v2.mp4"
)

if not video.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

# Check beginning, middle, and end.
steps_to_check = [1, 28, 53, 75, 100]

checks = []

for step in steps_to_check:

    matches = mapping[
        mapping["matched_step"] == step
    ]

    if matches.empty:
        raise RuntimeError(
            f"No matching frame for step {step}"
        )

    # Select the lowest-error frame for this step.
    best = matches.loc[
        matches["matching_mae"].idxmin()
    ]

    checks.append((
        step,
        int(best["video_frame"])
    ))

# Independently verify our known checkpoint.
checks.append((28, 485))

PANEL_HEIGHT = 580
PANEL_WIDTH = 960

canvas = np.full(
    (len(checks) * PANEL_HEIGHT, PANEL_WIDTH, 3),
    255,
    dtype=np.uint8
)

for row, (step, frame_number) in enumerate(checks):

    y = row * PANEL_HEIGHT

    reference = cv2.imread(
        f"results/reference_frames/frame_{step:03d}.png"
    )

    if reference is None:
        raise RuntimeError(
            f"Missing reference step {step}"
        )

    video.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_number
    )

    ok, recorded = video.read()

    if not ok:
        raise RuntimeError(
            f"Cannot read frame {frame_number}"
        )

    scene = recorded[20:678, 0:1152]

    scene = cv2.resize(
        scene,
        (480, 480),
        interpolation=cv2.INTER_AREA
    )

    reference = cv2.resize(
        reference,
        (480, 480)
    )

    # Display both images side by side.
    canvas[y+40:y+520, 0:480] = reference
    canvas[y+40:y+520, 480:960] = scene

    cv2.putText(
        canvas,
        f"Pristine step {step:03d}",
        (10, y+28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    cv2.putText(
        canvas,
        f"INSIGHTS frame {frame_number}",
        (490, y+28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    # Show original, unscaled step counter
    # so we can verify its actual number.
    counter = recorded[78:128, 35:435]

    canvas[
        y+525:y+575,
        500:900
    ] = counter

    print(
        f"Pristine step {step:3d} "
        f"vs INSIGHTS frame {frame_number}"
    )

video.release()

output = ROOT / "alignment_checkpoints.png"

cv2.imwrite(str(output), canvas)

print()
print("Saved:", output)
print("Visual verification image ready.")
