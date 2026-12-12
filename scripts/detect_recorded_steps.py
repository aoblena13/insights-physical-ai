import cv2
import numpy as np
import csv
import os

VIDEO_PATH = "results/insights_benchmark_v2.mp4"

START_FRAME = 435
END_FRAME = 620

# Counter location in recorded video
X, Y, W, H = 43, 82, 364, 35

# Generate templates from actual video observations
# We'll inspect these before performing detection.

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise RuntimeError(f"Cannot open {VIDEO_PATH}")

os.makedirs("results/step_samples", exist_ok=True)

# Save samples throughout the benchmark
sample_frames = [435, 460, 485, 510, 535, 560, 585, 610, 620]

for frame_number in sample_frames:
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = video.read()

    if not success:
        print(f"Could not read frame {frame_number}")
        continue

    counter = frame[Y:Y+H, X:X+W]

    output = f"results/step_samples/frame_{frame_number}.png"

    cv2.imwrite(output, counter)

    print(f"Saved: {output}")

video.release()

print("Counter samples extracted.")