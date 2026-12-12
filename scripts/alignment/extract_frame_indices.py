import cv2
import csv
import os

VIDEO_PATH = "results/insights_benchmark_v2.mp4"
OUTPUT_PATH = "results/video_frame_indices.csv"

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise RuntimeError("Could not open video")

os.makedirs("results", exist_ok=True)

frame_index = 0

with open(OUTPUT_PATH, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "frame_index",
        "timestamp_seconds"
    ])

    while True:
        success, frame = video.read()

        if not success:
            break

        timestamp = video.get(cv2.CAP_PROP_POS_MSEC) / 1000

        writer.writerow([
            frame_index,
            round(timestamp, 6)
        ])

        frame_index += 1

video.release()

print(f"Frames extracted: {frame_index}")
print(f"Saved: {OUTPUT_PATH}")