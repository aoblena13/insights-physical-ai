
import cv2
import numpy as np
import csv
from pathlib import Path

folder = Path("results/week6")
video = folder / "cropped_episode_002.mp4"
output = folder / "counter_alignment.csv"

START_FRAME = 340
END_FRAME = 450
STEPS = 71

cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise FileNotFoundError(video)

fps = cap.get(cv2.CAP_PROP_FPS)

# Recreate the step-counter appearance using
# the same font settings as the replay script.
reference = cv2.imread(
    str(folder / "reference_frames/frame_000.png")
)

if reference is None:
    raise FileNotFoundError("Reference frame missing")

def counter_region(image):
    # Isolate dark text in the counter area.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    region = gray[5:35, 5:145]
    return (region < 100).astype(np.uint8)


templates = []

for step in range(STEPS):
    image = reference.copy()

    cv2.putText(
        image,
        f"Step {step:03d}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    # Simulate the recording's resolution reduction
    image = cv2.resize(image, (288, 288))
    image = cv2.resize(image, (480, 480))

    templates.append(counter_region(image))

templates = np.array(templates)

records = []

for frame_num in range(START_FRAME, END_FRAME + 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ok, frame = cap.read()

    if not ok:
        break

    detected = counter_region(frame)

    errors = np.mean(
        np.abs(templates.astype(np.float32)
               - detected.astype(np.float32)),
        axis=(1, 2)
    )

    best_step = int(np.argmin(errors))

    # Compare best and second-best candidates
    ranked = np.argsort(errors)
    margin = float(
        errors[ranked[1]] - errors[ranked[0]]
    )

    records.append({
        "video_frame": frame_num,
        "video_time_s": frame_num / fps,
        "step": best_step,
        "counter_error": float(errors[best_step]),
        "confidence_margin": margin
    })

cap.release()

with open(output, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

# Report alignment coverage
observed = sorted(set(row["step"] for row in records))
missing = sorted(set(range(STEPS)) - set(observed))

print("\nWEEK 6 - STEP COUNTER ALIGNMENT")
print("--------------------------------")
print("Frames analyzed:", len(records))
print("Unique steps detected:", len(observed))
print("Steps not detected:", missing)

print("\nSTEP TRANSITIONS")
previous = None

for row in records:
    if row["step"] != previous:
        print(
            f"Frame {row['video_frame']} | "
            f"Step {row['step']:03d} | "
            f"Error {row['counter_error']:.4f}"
        )
        previous = row["step"]

print("\nSaved:", output)
