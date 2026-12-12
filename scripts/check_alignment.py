import cv2
import numpy as np
import os

reference = cv2.imread(
    "results/reference_frames/frame_028.png"
)

recorded = cv2.imread(
    "results/insights_simulator_crop.png"
)

if reference is None or recorded is None:
    raise RuntimeError("Could not load comparison images")

print("Reference resolution:", reference.shape[1], "x", reference.shape[0])
print("Recorded crop resolution:", recorded.shape[1], "x", recorded.shape[0])

# Resize each image proportionally for display
def fit_image(image, max_width=600, max_height=450):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h)
    return cv2.resize(
        image,
        (round(w * scale), round(h * scale))
    )

reference_view = fit_image(reference)
recorded_view = fit_image(recorded)

# Create a comparison canvas without distorting either image
canvas = np.full((500, 1250, 3), 255, dtype=np.uint8)

canvas[30:30 + reference_view.shape[0],
       20:20 + reference_view.shape[1]] = reference_view

canvas[30:30 + recorded_view.shape[0],
       630:630 + recorded_view.shape[1]] = recorded_view

cv2.putText(canvas, "MuJoCo Reference", (20, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

cv2.putText(canvas, "INSIGHTS Recording", (630, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

os.makedirs("results", exist_ok=True)

cv2.imwrite("results/alignment_comparison.png", canvas)

print("Saved results/alignment_comparison.png")