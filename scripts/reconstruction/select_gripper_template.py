
import cv2
from pathlib import Path

folder = Path("results/week6")

image = cv2.imread(
    str(folder / "reference_frame.png")
)

if image is None:
    raise FileNotFoundError("Reference image not found")

print("Draw a box around the stable gripper housing.")
print("Press ENTER to confirm.")

# Manually select the gripper housing
x, y, w, h = cv2.selectROI(
    "Select Gripper Housing",
    image,
    fromCenter=False,
    showCrosshair=True
)

cv2.destroyAllWindows()

if w == 0 or h == 0:
    raise ValueError("No region selected")

# Crop the selected housing
template = image[y:y+h, x:x+w]

# Save the template
cv2.imwrite(
    str(folder / "gripper_template.png"),
    template
)

print("Template saved!")
print(f"Location: ({x}, {y})")
print(f"Size: {w} x {h}")
