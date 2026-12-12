import cv2
import numpy as np

# Load a reference image
reference = cv2.imread(
    "results/reference_frames/frame_028.png"
)

# Open INSIGHTS video
video = cv2.VideoCapture(
    "results/insights_benchmark_v2.mp4"
)

if not video.isOpened():
    raise RuntimeError("Could not open INSIGHTS video")

# Frame 485 previously displayed STEP: 028
video.set(cv2.CAP_PROP_POS_FRAMES, 485)

success, recorded = video.read()
video.release()

if not success:
    raise RuntimeError("Could not read frame 485")

# Display the two images side by side
cv2.namedWindow("Reference Frame", cv2.WINDOW_NORMAL)
cv2.namedWindow("INSIGHTS Frame", cv2.WINDOW_NORMAL)

cv2.imshow("Reference Frame", reference)
cv2.imshow("INSIGHTS Frame", recorded)

print("Compare the robot positions and camera angles.")
print("Press any key to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()