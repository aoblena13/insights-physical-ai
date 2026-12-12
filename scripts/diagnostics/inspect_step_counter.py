import cv2
import os

VIDEO_PATH = "results/insights_benchmark_v2.mp4"
SAMPLE_FRAME = 500

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise RuntimeError("Could not open video")

video.set(cv2.CAP_PROP_POS_FRAMES, SAMPLE_FRAME)

success, frame = video.read()
video.release()

if not success:
    raise RuntimeError("Could not read sample frame")

print("Select the STEP counter region.")
print("Press ENTER after selecting it.")

roi = cv2.selectROI(
    "Select STEP Counter",
    frame,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)

if w == 0 or h == 0:
    raise RuntimeError("No region selected")

counter = frame[y:y+h, x:x+w]

os.makedirs("results", exist_ok=True)

cv2.imwrite(
    "results/step_counter_sample.png",
    counter
)

print()
print("Counter location:")
print(f"X: {x}")
print(f"Y: {y}")
print(f"Width: {w}")
print(f"Height: {h}")
print()
print("Saved: results/step_counter_sample.png")