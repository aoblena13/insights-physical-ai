
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import cv2
import csv
from pathlib import Path

gym.register_envs(gymnasium_robotics)

# Configuration
WIDTH = 480
HEIGHT = 480

folder = Path("results/week6")
folder.mkdir(parents=True, exist_ok=True)

# Load the existing gripper template
template = cv2.imread(str(folder / "gripper_template.png"))

if template is None:
    raise FileNotFoundError("Gripper template not found")

h, w = template.shape[:2]

# Load Week 5 recorded actions
with np.load("results/week5/dataset/episode_002.npz") as episode:
    actions = episode["actions"].copy()
    seed = int(episode["seed"])

# Create simulator
env = gym.make("FetchPickAndPlace-v4", max_episode_steps=100)
env.unwrapped.target_in_the_air = False

obs, info = env.reset(seed=seed)

model = env.unwrapped.model
data = env.unwrapped.data

# Use the same camera settings as our previous tests
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

renderer = mujoco.Renderer(
    model,
    width=WIDTH,
    height=HEIGHT
)

results = []
sample_steps = {0, 10, 20, 30, 40, 50, 60, len(actions)}

print("\nGRIPPER TRACKING TEST")
print("--------------------------------")


def analyze_frame(step):
    # Render current simulator state
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Match the template against the full image
    match = cv2.matchTemplate(
        image,
        template,
        cv2.TM_CCOEFF_NORMED
    )

    _, score, _, location = cv2.minMaxLoc(match)

    x, y = location
    center_x = x + w / 2
    center_y = y + h / 2

    # Record detection results
    results.append({
        "step": step,
        "pixel_x": center_x,
        "pixel_y": center_y,
        "match_score": score
    })

    # Draw detection rectangle
    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.circle(
        image,
        (round(center_x), round(center_y)),
        4,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        image,
        f"Step {step} | Score {score:.3f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2
    )

    # Save selected frames for visual inspection
    if step in sample_steps:
        path = folder / f"tracking_step_{step:03d}.png"
        cv2.imwrite(str(path), image)

    print(
        f"Step {step:03d} | "
        f"Center ({center_x:.1f}, {center_y:.1f}) | "
        f"Score {score:.4f}"
    )


try:
    # Check initial frame
    analyze_frame(0)

    # Replay and analyze every step
    for step, action in enumerate(actions, start=1):
        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        analyze_frame(step)

finally:
    renderer.close()
    env.close()

# Save tracking measurements
csv_path = folder / "gripper_tracking.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "step",
            "pixel_x",
            "pixel_y",
            "match_score"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# Summarize match scores
scores = np.array([
    row["match_score"] for row in results
])

print("\nTRACKING RESULTS")
print("--------------------------------")
print("Frames tested:", len(results))
print(f"Average match score: {scores.mean():.4f}")
print(f"Minimum match score: {scores.min():.4f}")
print(f"Maximum match score: {scores.max():.4f}")
print("Frames below 0.7:", int(np.sum(scores < 0.7)))
print("Saved CSV:", csv_path)
print("Saved sample images in:", folder)
