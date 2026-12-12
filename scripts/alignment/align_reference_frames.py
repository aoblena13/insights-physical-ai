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
    raise RuntimeError("Could not load images")

# Ignore the upper portion containing the step counter
# and use the lower robot/table region for matching.
ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
rec_gray = cv2.cvtColor(recorded, cv2.COLOR_BGR2GRAY)

# Try different scales because the displayed video
# may have resized the original MuJoCo image.
best_score = -1
best_result = None

for scale in np.linspace(0.5, 2.0, 61):

    new_width = int(reference.shape[1] * scale)
    new_height = int(reference.shape[0] * scale)

    if new_width > recorded.shape[1] or new_height > recorded.shape[0]:
        continue

    resized = cv2.resize(
        ref_gray,
        (new_width, new_height)
    )

    # Match using the central region to reduce the influence
    # of the benchmark overlay.
    result = cv2.matchTemplate(
        rec_gray,
        resized,
        cv2.TM_CCOEFF_NORMED
    )

    _, score, _, location = cv2.minMaxLoc(result)

    if score > best_score:
        best_score = score
        best_result = (
            scale,
            location,
            new_width,
            new_height
        )

print("Best similarity score:", round(best_score, 4))
print("Best alignment:", best_result)

if best_result is not None:

    scale, (x, y), w, h = best_result

    visualization = recorded.copy()

    cv2.rectangle(
        visualization,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        3
    )

    os.makedirs("results", exist_ok=True)

    cv2.imwrite(
        "results/alignment_detected.png",
        visualization
    )

    print("Saved results/alignment_detected.png")