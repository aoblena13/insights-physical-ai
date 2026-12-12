
import cv2
import numpy as np
from pathlib import Path

folder = Path("results/week6")
video_path = folder / "cropped_episode_002.mp4"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

# Inspect the approximate replay interval
start_time = 10.5
end_time = 15.0

# Sample every 0.2 seconds
times = np.arange(start_time, end_time + 0.001, 0.2)

tiles = []

for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t * 1000))
    ok, frame = cap.read()

    if not ok:
        continue

    frame_number = round(t * fps)

    # Crop the step counter from the top-left corner
    counter = frame[0:45, 0:145]

    # Enlarge it for easier reading
    counter = cv2.resize(
        counter, (290, 90),
        interpolation=cv2.INTER_NEAREST
    )

    # Add a label showing video time and frame
    tile = np.full((125, 290, 3), 255, dtype=np.uint8)
    tile[30:120, :] = counter

    cv2.putText(
        tile,
        f"Frame {frame_number} | {t:.1f}s",
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1
    )

    tiles.append(tile)

cap.release()

# Create a contact sheet with 3 columns
columns = 3
rows = int(np.ceil(len(tiles) / columns))

sheet = np.full(
    (rows * 125, columns * 290, 3),
    240,
    dtype=np.uint8
)

for i, tile in enumerate(tiles):
    row = i // columns
    col = i % columns

    sheet[
        row*125:(row+1)*125,
        col*290:(col+1)*290
    ] = tile

output = folder / "step_counter_timeline.png"
cv2.imwrite(str(output), sheet)

print("\nWEEK 6 - STEP COUNTER TIMELINE")
print("--------------------------------")
print("Video FPS:", fps)
print("Time interval:", start_time, "to", end_time)
print("Samples:", len(tiles))
print("Saved:", output)
