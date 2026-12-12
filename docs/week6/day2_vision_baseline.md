\# Week 6 — Day 2: Simple Vision Baseline



\## Goal

Develop a basic computer-vision method to track the robot's gripper and measure its accuracy.



\## 1. Gripper Geometry

\- Identified `robot0:grip` as the reference point for end-effector position.

\- Confirmed its XYZ coordinates match the simulator observations.

\- Measured the offset between the stable gripper housing geometry center and the reference point.

\- Housing-to-grip distance: \*\*0.1138 m (11.38 cm)\*\*.

\- Verified the geometric relationship with zero numerical error.



\## 2. Camera Geometry

\- Identified the simulator's active camera as a free camera.

\- Camera settings:

&#x20; - Look-at: (1.30, 0.75, 0.55)

&#x20; - Distance: 2.5

&#x20; - Azimuth: 132°

&#x20; - Elevation: −14°

\- Rendered a 480 × 480 reference image.

\- Projected the gripper's 3D position into image coordinates.

\- Projected pixel: \*\*(255.11, 245.09)\*\*.

\- Visually confirmed the projected point appeared near the gripper's expected reference location.



\## 3. OpenCV Template Matching

\- Selected the stable gripper housing as our tracking target.

\- Created `gripper\_template.png`.

\- Used OpenCV's `cv2.matchTemplate()` to locate the housing.

\- Initial template-matching score: \*\*1.0000\*\* on the source image.

\- Tested the same template across 71 frames from episode 002.



\*\*Tracking results:\*\*

\- Average matching score: 0.8335

\- Minimum matching score: 0.7514

\- Frames with score below 0.7: 0

\- Visually checked steps 20, 40, and 70.



\## 4. Tracking Error Evaluation

Compared OpenCV-detected housing positions against camera-projected housing geometry positions, corrected using the initial image-space offset.



\*\*Results:\*\*

\- Frames analyzed: 71

\- Mean error: \*\*0.874 pixels\*\*

\- Median error: 1.010 pixels

\- Maximum error: 1.686 pixels

\- Frames exceeding 5 pixels: 0



The initial offset was calibrated at frame 0, so these values represent agreement with an approximate geometric reference, not independent absolute tracking accuracy.



\## 5. Challenges and Limitations

\- A gripper's fingers change appearance when opening and closing.

\- Tracking the stable housing reduces this variation.

\- Template matching can still fail when appearance, scale, rotation, or visibility changes.

\- Current tests use clean simulator images, not INSIGHTS recordings.

\- Accurate 3D reconstruction requires depth information or additional geometric constraints.



\## Key Takeaways

1\. Basic computer vision can track a stable robot component across a simulated episode.

2\. MuJoCo provides useful camera and robot geometry for calibration.

3\. The housing center and the gripper reference point are different locations.

4\. Matching confidence is not the same as verified tracking accuracy.

5\. Ground-truth comparisons help quantify reconstruction performance.



\## Day 2 Outcome

Established a preliminary 2D computer-vision baseline using OpenCV template matching.



\*\*Mean geometric-reference disagreement: 0.874 pixels across 71 frames.\*\*



\## Next Steps

\- Test tracking on actual INSIGHTS video recordings.

\- Compare tracking accuracy between clean simulator frames and INSIGHTS recordings.

\- Investigate 3D end-effector reconstruction using camera geometry and depth constraints.

