
import csv
from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

WIDTH = 480
HEIGHT = 480

folder = Path("results/week6")
folder.mkdir(parents=True, exist_ok=True)

# Load template
template = cv2.imread(str(folder / "gripper_template.png"))
if template is None:
    raise FileNotFoundError("gripper_template.png not found")

th, tw = template.shape[:2]

# Load saved episode
with np.load("results/week5/dataset/episode_002.npz") as ep:
    actions = ep["actions"].copy()
    seed = int(ep["seed"])

# Create simulator
env = gym.make("FetchPickAndPlace-v4", max_episode_steps=100)
env.unwrapped.target_in_the_air = False
obs, info = env.reset(seed=seed)

model = env.unwrapped.model
data = env.unwrapped.data

# Locate housing geometry
geom_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "robot0:gripper_link"
)

# Set camera to our verified settings
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

renderer = mujoco.Renderer(
    model, width=WIDTH, height=HEIGHT
)

scene = mujoco.MjvScene(model, maxgeom=1000)
option = mujoco.MjvOption()


def project_housing():
    """Project the housing geometry center into image pixels."""
    mujoco.mjv_updateScene(
        model, data, option, None, camera,
        mujoco.mjtCatBit.mjCAT_ALL, scene
    )

    cam = scene.camera[0]

    position = np.array(cam.pos)
    forward = np.array(cam.forward)
    up = np.array(cam.up)

    forward /= np.linalg.norm(forward)
    up /= np.linalg.norm(up)

    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    point = data.geom_xpos[geom_id]
    delta = point - position

    depth = np.dot(delta, forward)
    if depth <= 0:
        raise ValueError("Housing is behind camera")

    x = np.dot(delta, right)
    y = np.dot(delta, up)

    focal = (
        HEIGHT * cam.frustum_near
        / (cam.frustum_top - cam.frustum_bottom)
    )

    return np.array([
        WIDTH / 2 + focal * x / depth,
        HEIGHT / 2 - focal * y / depth
    ])


def detect_housing():
    """Find the housing using only the rendered image."""
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    matches = cv2.matchTemplate(
        image, template, cv2.TM_CCOEFF_NORMED
    )

    _, score, _, location = cv2.minMaxLoc(matches)
    x, y = location

    center = np.array([
        x + tw / 2,
        y + th / 2
    ])

    return center, float(score), image


results = []
initial_offset = None

print("\nWEEK 6 - GRIPPER TRACKING ERROR")
print("--------------------------------")

try:
    for step in range(len(actions) + 1):

        if step > 0:
            obs, reward, terminated, truncated, info = (
                env.step(actions[step - 1])
            )

        # Image-only OpenCV detection
        detected, score, image = detect_housing()

        # Simulator-based geometric reference
        projected = project_housing()

        # Calibrate the difference between the template
        # center and the projected geometry center at step 0.
        if initial_offset is None:
            initial_offset = detected - projected

        # Predicted template center, assuming the initial
        # image-space offset remains approximately constant
        expected = projected + initial_offset

        error = float(np.linalg.norm(detected - expected))

        results.append({
            "step": step,
            "detected_x": detected[0],
            "detected_y": detected[1],
            "expected_x": expected[0],
            "expected_y": expected[1],
            "error_px": error,
            "match_score": score
        })

        # Save comparison images for visual inspection
        if step in (0, 20, 40, 70):
            output = image.copy()

            # Red: detected position
            cv2.circle(
                output,
                tuple(np.round(detected).astype(int)),
                5, (0, 0, 255), -1
            )

            # Blue: geometry-based expected position
            cv2.circle(
                output,
                tuple(np.round(expected).astype(int)),
                5, (255, 0, 0), 2
            )

            cv2.putText(
                output,
                f"Step {step} | Error {error:.2f}px",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 2
            )

            cv2.imwrite(
                str(folder / f"tracking_error_{step:03d}.png"),
                output
            )

finally:
    renderer.close()
    env.close()

# Save results
csv_path = folder / "tracking_error.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

errors = np.array([r["error_px"] for r in results])

print("Frames analyzed:", len(results))
print(f"Initial pixel offset: {initial_offset}")
print(f"Mean error: {errors.mean():.3f} pixels")
print(f"Median error: {np.median(errors):.3f} pixels")
print(f"Maximum error: {errors.max():.3f} pixels")
print(f"Frames above 5 px: {np.sum(errors > 5)}")
print("Saved CSV:", csv_path)
print("Saved comparison images in:", folder)
