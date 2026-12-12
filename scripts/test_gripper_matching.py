
import cv2
from pathlib import Path

folder = Path("results/week6")

# Load the full simulator image
image = cv2.imread(str(folder / "reference_frame.png"))

# Load our selected gripper housing template
template = cv2.imread(str(folder / "gripper_template.png"))

if image is None or template is None:
    raise FileNotFoundError("Image or template not found")

# Get template dimensions
h, w = template.shape[:2]

# Search the image for the template
result = cv2.matchTemplate(
    image,
    template,
    cv2.TM_CCOEFF_NORMED
)

# Find the strongest match
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

x, y = max_loc

# Draw a rectangle around the detected housing
output = image.copy()

cv2.rectangle(
    output,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    2
)

# Mark the center of the detected template
center_x = x + w // 2
center_y = y + h // 2

cv2.circle(
    output,
    (center_x, center_y),
    4,
    (0, 0, 255),
    -1
)

# Save the result
output_path = folder / "gripper_match_result.png"
cv2.imwrite(str(output_path), output)

print("\nGRIPPER TEMPLATE MATCHING")
print("--------------------------------")
print(f"Match confidence score: {max_val:.4f}")
print(f"Detected location: ({x}, {y})")
print(f"Detected center: ({center_x}, {center_y})")
print("Saved:", output_path)
