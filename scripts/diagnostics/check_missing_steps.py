
import cv2
import numpy as np
from pathlib import Path

folder = Path("results/week6")
video = folder / "cropped_episode_002.mp4"

cap = cv2.VideoCapture(str(video))

frames_to_check = [391, 392, 393, 394, 421, 422, 423, 424, 425]

tiles = []

for frame_num in frames_to_check:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ok, frame = cap.read()

    if not ok:
        continue

    # Crop and enlarge the step counter
    counter = frame[0:45, 0:145]
    counter = cv2.resize(
        counter,
        (290, 90),
        interpolation=cv2.INTER_NEAREST
    )

    tile = np.full((125, 290, 3), 255, dtype=np.uint8)
    tile[30:120, :] = counter

    cv2.putText(
        tile,
        f"Video Frame {frame_num}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1
    )

    tiles.append(tile)

cap.release()

cols = 3
rows = int(np.ceil(len(tiles) / cols))

sheet = np.full(
    (rows * 125, cols * 290, 3),
    240,
    dtype=np.uint8
)

for i, tile in enumerate(tiles):
    r, c = divmod(i, cols)
    sheet[
        r*125:(r+1)*125,
        c*290:(c+1)*290
    ] = tile

output = folder / "missing_steps_check.png"
cv2.imwrite(str(output), sheet)

print("Saved:", output)
