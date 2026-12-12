
"""Experiment 10: measure pristine MP4 encoding differences."""

import cv2
import numpy as np

VIDEO = "results/pristine_benchmark.mp4"
REFERENCE = "results/reference_frames"

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Cannot open pristine video")

errors = []
squared_errors = []

for step in range(1, 101):

    success, encoded = cap.read()

    if not success:
        raise RuntimeError(
            f"Missing encoded frame {step}"
        )

    original = cv2.imread(
        f"{REFERENCE}/frame_{step:03d}.png"
    )

    if original is None:
        raise RuntimeError(
            f"Missing reference frame {step}"
        )

    if encoded.shape != original.shape:
        raise RuntimeError(
            f"Resolution mismatch at step {step}"
        )

    # Exclude the same region used in Experiment 10.
    mask = np.ones(
        original.shape[:2],
        dtype=bool
    )

    mask[:90, :285] = False

    difference = (
        encoded.astype(np.float32)
        - original.astype(np.float32)
    )

    valid = difference[mask]

    errors.append(
        np.mean(np.abs(valid))
    )

    squared_errors.append(
        np.mean(valid ** 2)
    )

cap.release()

mae = float(np.mean(errors))
mse = float(np.mean(squared_errors))

psnr = (
    float("inf")
    if mse == 0
    else 10 * np.log10(255 ** 2 / mse)
)

print("\nPRISTINE VIDEO COMPRESSION")
print("--------------------------------")
print("Frames compared:", len(errors))
print("PNG vs pristine MP4 MAE:", round(mae, 4))
print("PNG vs pristine MP4 PSNR:", round(psnr, 4), "dB")

print("\nPrevious INSIGHTS comparison:")
print("PNG vs INSIGHTS MAE: 6.1673")
print("PNG vs INSIGHTS PSNR: 28.4504 dB")
