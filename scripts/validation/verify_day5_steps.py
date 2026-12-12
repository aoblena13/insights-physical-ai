
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

VIDEO = "results/insights_day5.mp4"
OUTPUT = Path("results/day5_comparison")
OUTPUT.mkdir(parents=True, exist_ok=True)

video = cv2.VideoCapture(VIDEO)

if not video.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

# Examine all 120 simulation frames
for group in range(3):
    start = 65 + group * 40
    end = start + 40

    fig, axes = plt.subplots(10, 4, figsize=(16, 18))

    for ax, frame_number in zip(axes.flat, range(start, end)):
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = video.read()

        if not success:
            raise RuntimeError(f"Cannot read frame {frame_number}")

        # Crop visible step counter
        counter = frame[75:115, 65:290]
        counter = cv2.cvtColor(counter, cv2.COLOR_BGR2RGB)

        ax.imshow(counter)
        ax.set_title(f"Frame {frame_number}", fontsize=10)
        ax.axis("off")

    plt.tight_layout()

    output_file = OUTPUT / f"step_counters_{group + 1}.png"
    plt.savefig(output_file, dpi=150)
    plt.close()

    print("Saved:", output_file)

video.release()

print("\nAll 120 frames extracted successfully.")
