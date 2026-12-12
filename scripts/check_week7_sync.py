import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
import cv2

gym.register_envs(gymnasium_robotics)

episode = "episode_042"
target_step = 10

data = np.load(f"results/week5/dataset/{episode}.npz")
labels = pd.read_csv(f"results/week7/labels/{episode}.csv")
row = labels[labels.step == target_step].iloc[0]

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)
env.unwrapped.target_in_the_air = False

try:
    obs, info = env.reset(seed=int(data["seed"]))

    # Reproduce the original capture sequence
    for step in range(target_step + 1):
        if step > 0:
            obs, reward, terminated, truncated, info = (
                env.step(data["actions"][step - 1])
            )

        image = env.render()

    # Compare the independently rendered image
    saved_image = cv2.imread(row.image_path)
    replay_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Compare the XYZ coordinates
    saved_xyz = row[["x", "y", "z"]].to_numpy(dtype=float)
    replay_xyz = obs["observation"][:3]

    print("Image pixels match:",
          np.array_equal(saved_image, replay_image))

    print("XYZ difference (meters):",
          np.linalg.norm(saved_xyz - replay_xyz))

finally:
    env.close()