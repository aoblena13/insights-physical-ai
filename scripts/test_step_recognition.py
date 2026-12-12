import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
SCALE = 0.65
THICKNESS = 2

SAMPLES = {
    "results/step_samples/frame_485.png": "028",
    "results/step_samples/frame_560.png": "068",
}

# The step number begins after "STEP: "
# We will compare the full counter against generated templates.

def create_template(step, width, height):
    image = np.zeros((height, width, 3), dtype=np.uint8)

    text = f"STEP: {step:03d} / 100"

    cv2.putText(
        image,
        text,
        (0, 25),
        FONT,
        SCALE,
        (255, 255, 255),
        THICKNESS
    )

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_step(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Binary threshold helps isolate white text.
    _, binary = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)

    best_step = None
    best_score = float("-inf")

    for step in range(1, 101):
        template = create_template(
            step,
            gray.shape[1],
            gray.shape[0]
        )

        # Allow a small position offset.
        for dx in range(-5, 6):
            for dy in range(-5, 6):
                shifted = np.roll(template, (dy, dx), axis=(0, 1))

                score = cv2.matchTemplate(
                    binary,
                    shifted,
                    cv2.TM_CCOEFF_NORMED
                )[0, 0]

                if score > best_score:
                    best_score = score
                    best_step = step

    return best_step, best_score


for path, expected in SAMPLES.items():
    image = cv2.imread(path)

    if image is None:
        raise RuntimeError(f"Could not open {path}")

    step, score = detect_step(image)

    print(f"File: {path}")
    print(f"Expected: {expected}")
    print(f"Detected: {step:03d}")
    print(f"Match score: {score:.4f}")
    print()