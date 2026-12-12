
import cv2

# -------------------------
# Open INSIGHTS recording
# -------------------------

video = cv2.VideoCapture("results/insights_day5.mp4")

# Read frame 100
video.set(cv2.CAP_PROP_POS_FRAMES, 100)
success, frame = video.read()

video.release()

if not success:
    raise RuntimeError("Could not read video frame")

# -------------------------
# Crop simulator area
# -------------------------

# Coordinates we measured earlier
x = 52
y = 65
w = 480
h = 482

cropped = frame[y:y+h, x:x+w].copy()

# Resize to match 480x480 reference
cropped = cv2.resize(cropped, (480, 480))

# Save original crop
cv2.imwrite("results/day5_crop_check.png", cropped)

# -------------------------
# Exclude step counter
# -------------------------

# Black out the yellow step counter
cropped[0:50, 0:180] = 0

# Save image without counter
cv2.imwrite(
    "results/day5_crop_no_counter.png",
    cropped
)

print("Saved: results/day5_crop_check.png")
print("Saved: results/day5_crop_no_counter.png")
print("Done!")
