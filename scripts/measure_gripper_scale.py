
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

folder = Path("results/week6")

video_path = folder / "cropped_episode_002.mp4"
tracking_path = folder / "insights_tracking_comparison.csv"

# Find the gripper template
candidates = [
    folder / "gripper_template.png",
    Path("gripper_template.png"),
    Path("results/gripper_template.png"),
]

template_path = next(
    (p for p in candidates if p.exists()),
    None
)

if template_path is None:
    raise FileNotFoundError(
        "Could not find gripper_template.png. "
        "Update candidates with its location."
    )

template = cv2.imread(str(template_path))

if template is None:
    raise ValueError("Unable to load gripper template")

with open(tracking_path, newline="") as f:
    rows = sorted(
        csv.DictReader(f),
        key=lambda r: int(r["step"])
    )

# Test different apparent gripper sizes
scales = np.arange(0.75, 1.251, 0.025)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(video_path)

results = []

for row in rows:
    step = int(row["step"])
    frame_number = int(row["video_frame"])

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()

    if not success:
        raise RuntimeError(
            f"Cannot read video frame {frame_number}"
        )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(
        template, cv2.COLOR_BGR2GRAY
    )

    # Use original tracker location to limit search
    expected_x = float(row["recorded_x"])
    expected_y = float(row["recorded_y"])

    best_score = -1.0
    best_scale = None

    for scale in scales:
        resized = cv2.resize(
            template_gray,
            None,
            fx=float(scale),
            fy=float(scale),
            interpolation=cv2.INTER_LINEAR
        )

        h, w = resized.shape[:2]

        if h >= gray.shape[0] or w >= gray.shape[1]:
            continue

        # Search within 25 pixels of original detection
        left = max(0, int(expected_x - 25 - w / 2))
        top = max(0, int(expected_y - 25 - h / 2))
        right = min(gray.shape[1], int(expected_x + 25 + w / 2))
        bottom = min(gray.shape[0], int(expected_y + 25 + h / 2))

        region = gray[top:bottom, left:right]

        if region.shape[0] < h or region.shape[1] < w:
            continue

        match = cv2.matchTemplate(
            region,
            resized,
            cv2.TM_CCOEFF_NORMED
        )

        _, score, _, _ = cv2.minMaxLoc(match)

        if score > best_score:
            best_score = score
            best_scale = float(scale)

    if best_scale is None:
        raise RuntimeError(f"No match for step {step}")

    results.append((step, best_scale, best_score))

cap.release()

# Save measurements
output_csv = folder / "gripper_scale_measurements.csv"

with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "scale", "match_score"])
    writer.writerows(results)

steps = np.array([r[0] for r in results])
measured_scales = np.array([r[1] for r in results])
scores = np.array([r[2] for r in results])

# Plot scale over time
plt.figure(figsize=(9, 5))
plt.plot(steps, measured_scales, marker=".", markersize=4)
plt.axhline(1.0, linestyle="--", label="Original template size")
plt.xlabel("Simulation Step")
plt.ylabel("Best-Matching Template Scale")
plt.title("Gripper Apparent Size in INSIGHTS Video")
plt.grid(True)
plt.legend()
plt.tight_layout()

output_plot = folder / "gripper_scale_plot.png"
plt.savefig(output_plot, dpi=160)
plt.close()

print("\nWEEK 6 - GRIPPER SCALE TEST")
print("--------------------------------")
print("Positions analyzed:", len(results))
print(f"Minimum detected scale: {measured_scales.min():.3f}")
print(f"Maximum detected scale: {measured_scales.max():.3f}")
print(f"Mean detected scale: {measured_scales.mean():.3f}")
print(f"Mean template match score: {scores.mean():.4f}")
print("Measurements saved:", output_csv)
print("Graph saved:", output_plot)
