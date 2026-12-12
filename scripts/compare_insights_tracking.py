
import csv
from pathlib import Path

import cv2
import numpy as np

folder = Path("results/week6")
reference_folder = folder / "reference_frames"

video_path = folder / "cropped_episode_002.mp4"
alignment_path = folder / "counter_alignment.csv"
template_path = folder / "gripper_template.png"

template = cv2.imread(str(template_path))

if template is None:
    raise FileNotFoundError(template_path)

th, tw = template.shape[:2]


def detect_gripper(image):
    """Find the gripper housing using OpenCV."""
    matches = cv2.matchTemplate(
        image,
        template,
        cv2.TM_CCOEFF_NORMED
    )

    _, score, _, location = cv2.minMaxLoc(matches)

    x, y = location

    center = np.array([
        x + tw / 2,
        y + th / 2
    ])

    return center, float(score)


# Read step-counter alignment
with open(alignment_path, newline="") as f:
    alignment = list(csv.DictReader(f))

# Select one recorded frame per identified step.
# Prefer the frame with the lowest counter error.
selected = {}

for row in alignment:
    step = int(row["step"])
    frame_number = int(row["video_frame"])
    error = float(row["counter_error"])

    if step not in selected or error < selected[step][1]:
        selected[step] = (frame_number, error)


cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(video_path)

results = []
registration_offset = None

print("\nWEEK 6 - INSIGHTS TRACKING COMPARISON")
print("--------------------------------")

try:
    for step in sorted(selected):

        frame_number, counter_error = selected[step]

        # Load clean simulator reference
        reference = cv2.imread(
            str(reference_folder / f"frame_{step:03d}.png")
        )

        if reference is None:
            raise FileNotFoundError(
                f"Missing reference for step {step}"
            )

        # Load corresponding INSIGHTS frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, recorded = cap.read()

        if not ok:
            raise RuntimeError(
                f"Cannot read video frame {frame_number}"
            )

        # Detect housing independently in both images
        clean_pos, clean_score = detect_gripper(reference)
        recorded_pos, recorded_score = detect_gripper(recorded)

        # Use step 0 to correct a fixed image-registration offset
        if registration_offset is None:
            if step != 0:
                raise RuntimeError("Step 0 required for calibration")

            registration_offset = recorded_pos - clean_pos

        # Compare detections after offset correction
        difference = (
            recorded_pos - registration_offset - clean_pos
        )

        error_px = float(np.linalg.norm(difference))

        results.append({
            "step": step,
            "video_frame": frame_number,
            "clean_x": clean_pos[0],
            "clean_y": clean_pos[1],
            "recorded_x": recorded_pos[0],
            "recorded_y": recorded_pos[1],
            "clean_score": clean_score,
            "recorded_score": recorded_score,
            "difference_px": error_px
        })

        # Save selected visual comparisons
        if step in (0, 20, 40, 70):
            preview = recorded.copy()

            cv2.circle(
                preview,
                tuple(np.round(recorded_pos).astype(int)),
                5, (0, 0, 255), -1
            )

            expected = clean_pos + registration_offset

            cv2.circle(
                preview,
                tuple(np.round(expected).astype(int)),
                6, (255, 0, 0), 2
            )

            cv2.putText(
                preview,
                f"Step {step} | Difference {error_px:.2f}px",
                (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 2
            )

            cv2.imwrite(
                str(folder / f"insights_compare_{step:03d}.png"),
                preview
            )

finally:
    cap.release()


# Save results
output_csv = folder / "insights_tracking_comparison.csv"

with open(output_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# Summary
errors = np.array([
    row["difference_px"] for row in results
])

scores = np.array([
    row["recorded_score"] for row in results
])

missing = sorted(
    set(range(71)) - set(selected)
)

print("Steps compared:", len(results))
print("Missing step labels:", missing)
print("Registration offset:", registration_offset)
print(f"Mean detection difference: {errors.mean():.3f} px")
print(f"Median detection difference: {np.median(errors):.3f} px")
print(f"Maximum detection difference: {errors.max():.3f} px")
print(f"Mean INSIGHTS match score: {scores.mean():.4f}")
print("Saved:", output_csv)
