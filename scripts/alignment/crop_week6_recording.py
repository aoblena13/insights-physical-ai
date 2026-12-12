
import cv2
from pathlib import Path

folder = Path("results/week6")

video_path = folder / "insights_episode_002.mp4"
output_path = folder / "cropped_episode_002.mp4"
preview_path = folder / "crop_preview.png"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Simulator image location in INSIGHTS recording
x, y = 98, 118
w, h = 288, 288

# Output matches clean reference resolution
size = (480, 480)

writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    size
)

if not writer.isOpened():
    raise RuntimeError("Could not create cropped video")

frame_number = 0
preview_saved = False

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cropped = frame[y:y+h, x:x+w]

    resized = cv2.resize(
        cropped,
        size,
        interpolation=cv2.INTER_LINEAR
    )

    writer.write(resized)

    # Save a preview during robot playback
    if frame_number == 390:
        cv2.imwrite(str(preview_path), resized)
        preview_saved = True

    frame_number += 1

cap.release()
writer.release()

print("\nWEEK 6 - VIDEO CROPPING")
print("--------------------------------")
print("Original frames:", total_frames)
print("Frames processed:", frame_number)
print("FPS:", fps)
print("Output resolution: 480 x 480")
print("Cropped video:", output_path)

if preview_saved:
    print("Preview image:", preview_path)
