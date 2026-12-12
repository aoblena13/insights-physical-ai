
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

REFERENCE = "results/reference_frames/frame_053.png"
VIDEO = "results/insights_day5.mp4"
FRAMES = [126, 127, 128]

OUTPUT = Path("results/day5_comparison")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load reference
reference = cv2.imread(REFERENCE)

if reference is None:
    raise RuntimeError("Reference frame not found")

# Exclude step counter from measurements
mask = np.ones((480, 480), dtype=bool)
mask[0:50, 0:180] = False

video = cv2.VideoCapture(VIDEO)

if not video.isOpened():
    raise RuntimeError("Cannot open INSIGHTS video")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB))
axes[0].set_title("Reference Step 53")
axes[0].axis("off")

print("\nSTEP 53 COMPARISON")
print("--------------------------")

for i, frame_number in enumerate(FRAMES):
    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()

    if not success:
        raise RuntimeError(f"Cannot read frame {frame_number}")

    # Crop simulator and resize
    captured = frame[65:547, 52:532].copy()
    captured = cv2.resize(captured, (480, 480))

    # Compare only unmasked pixels
    a = reference[mask].astype(np.float32)
    b = captured[mask].astype(np.float32)

    difference = a - b

    mae = np.mean(np.abs(difference))
    mse = np.mean(difference ** 2)

    psnr = (
        float("inf") if mse == 0
        else 10 * np.log10(255 ** 2 / mse)
    )

    print(
        f"Frame {frame_number}: "
        f"MAE={mae:.3f}, PSNR={psnr:.2f} dB"
    )

    axes[i + 1].imshow(
        cv2.cvtColor(captured, cv2.COLOR_BGR2RGB)
    )
    axes[i + 1].set_title(
        f"Frame {frame_number}\nMAE={mae:.3f}"
    )
    axes[i + 1].axis("off")

video.release()

plt.tight_layout()

path = OUTPUT / "step53_comparison.png"
plt.savefig(path, dpi=150)
plt.close()

print("\nSaved:", path)
