
import cv2
import numpy as np
import csv
from pathlib import Path

folder = Path("results/week6")
reference_folder = folder / "reference_frames"
output_folder = folder / "aligned_frames"
output_folder.mkdir(parents=True, exist_ok=True)

START_FRAME = 340
END_FRAME = 434
NUM_STEPS = 71

# Load clean reference images
references = []

for step in range(NUM_STEPS):
    path = reference_folder / f"frame_{step:03d}.png"
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(path)

    references.append(image)


def prepare(image):
    """Prepare image for visual comparison."""
    image = cv2.resize(image, (240, 240))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ignore step counter
    gray[0:25, 0:90] = 0

    return gray.astype(np.float32)


ref_images = np.array([prepare(im) for im in references])

# Read replay frames
cap = cv2.VideoCapture(
    str(folder / "cropped_episode_002.mp4")
)

if not cap.isOpened():
    raise RuntimeError("Cannot open cropped video")

fps = cap.get(cv2.CAP_PROP_FPS)

frames = []

for frame_num in range(START_FRAME, END_FRAME + 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ok, frame = cap.read()

    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_num}")

    frames.append(frame)

cap.release()

# Calculate matching errors between every
# recorded frame and every reference step
costs = np.zeros((len(frames), NUM_STEPS))

for i, frame in enumerate(frames):
    processed = prepare(frame)

    costs[i] = np.mean(
        np.abs(ref_images - processed),
        axis=(1, 2)
    )

# Align in chronological order using dynamic programming.
# Allow consecutive frames to show the same step,
# or to advance by one or more steps.
n = len(frames)
dp = np.full((n, NUM_STEPS), np.inf)
previous = np.full((n, NUM_STEPS), -1, dtype=int)

dp[0, 0] = costs[0, 0]

for i in range(1, n):
    for step in range(NUM_STEPS):
        for prior_step in range(max(0, step - 3), step + 1):
            skipped = step - prior_step - 1

            # Small penalty for skipping steps
            penalty = 0.3 * max(0, skipped)

            candidate = (
                dp[i - 1, prior_step]
                + costs[i, step]
                + penalty
            )

            if candidate < dp[i, step]:
                dp[i, step] = candidate
                previous[i, step] = prior_step

# End at step 70, which the counter visibly reaches
alignment = np.zeros(n, dtype=int)
alignment[-1] = NUM_STEPS - 1

for i in range(n - 1, 0, -1):
    alignment[i - 1] = previous[i, alignment[i]]

# Choose one representative video frame for each
# step assigned by the alignment
rows = []
selected = {}

for i, step in enumerate(alignment):
    video_frame = START_FRAME + i
    error = float(costs[i, step])

    rows.append({
        "video_frame": video_frame,
        "video_time_s": video_frame / fps,
        "matched_step": int(step),
        "matching_error": error
    })

    if (
        step not in selected
        or error < selected[step][1]
    ):
        selected[step] = (i, error)

for step, (i, error) in selected.items():
    cv2.imwrite(
        str(output_folder / f"step_{step:03d}.png"),
        frames[i]
    )

# Save alignment CSV
csv_path = folder / "sequence_alignment.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

# Create a contact sheet showing representative
# frames with their visible step counters
tiles = []

for step in range(0, NUM_STEPS, 5):
    if step not in selected:
        continue

    i, error = selected[step]
    image = frames[i].copy()

    tile = cv2.resize(image, (240, 240))

    cv2.putText(
        tile,
        f"Assigned {step:03d}",
        (8, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        2
    )

    tiles.append(tile)

if tiles:
    cols = 3
    rows_count = int(np.ceil(len(tiles) / cols))

    sheet = np.full(
        (rows_count * 240, cols * 240, 3),
        255,
        dtype=np.uint8
    )

    for j, tile in enumerate(tiles):
        r, c = divmod(j, cols)
        sheet[
            r*240:(r+1)*240,
            c*240:(c+1)*240
        ] = tile

    cv2.imwrite(
        str(folder / "alignment_check.png"),
        sheet
    )

print("\nWEEK 6 - SEQUENCE ALIGNMENT")
print("--------------------------------")
print("Video frames analyzed:", n)
print("Reference states:", NUM_STEPS)
print("Steps assigned:", len(selected))
print("Steps not assigned:",
      sorted(set(range(NUM_STEPS)) - set(selected)))
print("Saved alignment:", csv_path)
print("Saved verification image:",
      folder / "alignment_check.png")
