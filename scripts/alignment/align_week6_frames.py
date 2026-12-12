
import cv2
import numpy as np
import csv
from pathlib import Path

folder = Path("results/week6")
reference_folder = folder / "reference_frames"

video_path = folder / "cropped_episode_002.mp4"
output_path = folder / "frame_alignment.csv"

# Load reference frames for steps 0-70
references = []

for step in range(71):
    path = reference_folder / f"frame_{step:03d}.png"
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(f"Missing reference: {path}")

    references.append(image)

# Ignore the area containing the step counter.
# Compare the rest of the simulator image.
def prepare(image):
    image = cv2.resize(image, (240, 240))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ignore step counter in upper-left corner
    gray[0:25, 0:90] = 0

    return gray.astype(np.float32)


reference_images = np.array([
    prepare(image) for image in references
])

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
results = []

frame_number = 0

print("\nWEEK 6 - FRAME ALIGNMENT")
print("--------------------------------")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    processed = prepare(frame)

    # Compare this INSIGHTS frame to every reference step
    errors = np.mean(
        np.abs(reference_images - processed),
        axis=(1, 2)
    )

    # Find the closest reference frame
    best_step = int(np.argmin(errors))
    best_error = float(errors[best_step])

    results.append({
        "video_frame": frame_number,
        "video_time_s": frame_number / fps,
        "matched_step": best_step,
        "matching_error": best_error
    })

    frame_number += 1

cap.release()

# Save all matches
with open(output_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

# Display changes in matched steps
print("Video frames analyzed:", len(results))
print("Reference steps:", len(references))
print("Video FPS:", fps)

print("\nMATCHED STEP CHANGES")
print("--------------------------------")

previous_step = None

for row in results:
    step = row["matched_step"]

    if step != previous_step:
        print(
            f"Frame {row['video_frame']:03d} | "
            f"Time {row['video_time_s']:.2f}s | "
            f"Step {step:03d} | "
            f"Error {row['matching_error']:.2f}"
        )

        previous_step = step

print("\nSaved:", output_path)
