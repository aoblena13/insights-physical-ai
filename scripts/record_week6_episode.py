
import time
from pathlib import Path

import cv2
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

WIDTH = 480
HEIGHT = 480
TARGET_FPS = 25

folder = Path("results/week6")
reference_folder = folder / "reference_frames"
reference_folder.mkdir(parents=True, exist_ok=True)

# Load our Week 5 episode
with np.load("results/week5/dataset/episode_002.npz") as ep:
    actions = ep["actions"].copy()
    seed = int(ep["seed"])

# Create the same simulator configuration
env = gym.make(
    "FetchPickAndPlace-v4",
    max_episode_steps=100
)

env.unwrapped.target_in_the_air = False
obs, info = env.reset(seed=seed)

# Use our calibrated camera settings
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.55]
camera.distance = 2.5
camera.azimuth = 132.0
camera.elevation = -14.0

renderer = mujoco.Renderer(
    env.unwrapped.model,
    width=WIDTH,
    height=HEIGHT
)

window_name = "Week 6 INSIGHTS Replay"
cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)


def show_frame(step):
    renderer.update_scene(env.unwrapped.data, camera=camera)

    rgb = renderer.render()
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Save clean reference frame
    cv2.imwrite(
        str(reference_folder / f"frame_{step:03d}.png"),
        image
    )

    # Display step counter for alignment
    display = image.copy()

    cv2.putText(
        display,
        f"Step {step:03d}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    cv2.imshow(window_name, display)
    return cv2.waitKey(1) & 0xFF


print("\nWEEK 6 - INSIGHTS REPLAY")
print("--------------------------------")
print("Seed:", seed)
print("Actions:", len(actions))
print("Resolution:", f"{WIDTH}x{HEIGHT}")

try:
    # Show initial frame
    show_frame(0)

    print("\nStarting playback in 3 seconds...")
    cv2.waitKey(3000)

    # Replay the saved actions
    for step, action in enumerate(actions, start=1):
        start = time.perf_counter()

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        key = show_frame(step)

        if key == ord("q"):
            print("Playback interrupted")
            break

        # Try to maintain 25 simulator steps per second
        elapsed = time.perf_counter() - start
        remaining = max(0, 1 / TARGET_FPS - elapsed)
        time.sleep(remaining)

    print("\nReplay finished.")
    print("Final simulator success:", bool(info["is_success"]))
    print("Reference images saved:", reference_folder)

    print("\nPress any key in the video window to close.")
    cv2.waitKey(0)

finally:
    renderer.close()
    env.close()
    cv2.destroyAllWindows()
