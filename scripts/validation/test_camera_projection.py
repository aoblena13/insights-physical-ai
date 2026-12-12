
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import cv2
from pathlib import Path

gym.register_envs(gymnasium_robotics)

WIDTH = 480
HEIGHT = 480

output = Path("results/week6")
output.mkdir(parents=True, exist_ok=True)

# Create simulator
env = gym.make("FetchPickAndPlace-v4")
obs, info = env.reset(seed=1001)

model = env.unwrapped.model
data = env.unwrapped.data

# Match the free-camera settings we inspected
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

# Render an image using that camera
renderer = mujoco.Renderer(
    model,
    height=HEIGHT,
    width=WIDTH
)

renderer.update_scene(data, camera=camera)
image = renderer.render().copy()

# Access the camera's actual projection parameters
scene = mujoco.MjvScene(model, maxgeom=1000)
option = mujoco.MjvOption()

mujoco.mjv_updateScene(
    model,
    data,
    option,
    None,
    camera,
    mujoco.mjtCatBit.mjCAT_ALL,
    scene
)

gl_camera = scene.camera[0]

camera_pos = np.array(gl_camera.pos)
forward = np.array(gl_camera.forward)
up = np.array(gl_camera.up)

forward /= np.linalg.norm(forward)
up /= np.linalg.norm(up)

right = np.cross(forward, up)
right /= np.linalg.norm(right)

# Locate robot0:grip in world coordinates
site_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_SITE,
    "robot0:grip"
)

grip_xyz = data.site_xpos[site_id].copy()

# Transform world position into camera coordinates
delta = grip_xyz - camera_pos

x_cam = np.dot(delta, right)
y_cam = np.dot(delta, up)
depth = np.dot(delta, forward)

if depth <= 0:
    raise ValueError("Gripper is behind the camera")

# Camera focal length in pixel units
focal_pixels = (
    HEIGHT * gl_camera.frustum_near
    / (gl_camera.frustum_top - gl_camera.frustum_bottom)
)

# Project 3D position into 2D image pixels
pixel_x = WIDTH / 2 + focal_pixels * x_cam / depth
pixel_y = HEIGHT / 2 - focal_pixels * y_cam / depth

print("\nCAMERA PROJECTION RESULTS")
print("--------------------------------")
print("Gripper XYZ:", grip_xyz)
print("Camera distance to point:", np.linalg.norm(delta))
print("Depth along viewing direction:", depth)
print("Vertical FOV:", model.vis.global_.fovy)
print(f"Projected pixel: ({pixel_x:.2f}, {pixel_y:.2f})")

# Draw the predicted gripper point
image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

cv2.imwrite(
    "results/week6/reference_frame.png",
    image_bgr
)

px = int(round(pixel_x))
py = int(round(pixel_y))

cv2.circle(
    image_bgr,
    (px, py),
    6,
    (0, 255, 0),
    -1
)

cv2.putText(
    image_bgr,
    "robot0:grip",
    (px + 10, py - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.45,
    (0, 255, 0),
    1
)

# Save the annotated image
path = output / "camera_projection.png"
cv2.imwrite(str(path), image_bgr)

print("Saved image:", path)

renderer.close()
env.close()
