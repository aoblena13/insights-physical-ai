
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from pathlib import Path

gym.register_envs(gymnasium_robotics)

# Load an episode we already recorded
data = np.load("results/week5/dataset/episode_002.npz")

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

env.unwrapped.target_in_the_air = False

obs, info = env.reset(seed=int(data["seed"]))

# Step 0: initial observation and image
replayed = [obs["observation"][:6].copy()]
frame = env.render()

# Replay every saved action
for action in data["actions"]:
    obs, reward, terminated, truncated, info = env.step(action)

    replayed.append(obs["observation"][:6].copy())
    frame = env.render()

    # Save synchronized image and XYZ for step 1
    if len(replayed) == 2:
        Path("results/week7").mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            "results/week7/episode_002_step_001_pair.npz",
            image=frame.copy(),
            xyz=obs["observation"][:3].copy()
        )

        print("Saved synchronized image-XYZ pair for step 1")

env.close()

# Compare against the original saved positions
replayed = np.array(replayed)
original = data["observations"][:, :6]

gripper_error = np.linalg.norm(
    replayed[:, :3] - original[:, :3], axis=1
)

block_error = np.linalg.norm(
    replayed[:, 3:6] - original[:, 3:6], axis=1
)

print("Saved observations:", len(original))
print("Replayed observations:", len(replayed))
print("RGB frame shape:", frame.shape)
print("Max gripper error:", np.max(gripper_error), "m")
print("Max block error:", np.max(block_error), "m")

print("\nREPLAY ERROR DIAGNOSTIC")
print("Initial gripper error:", gripper_error[0], "m")
print("Initial block error:", block_error[0], "m")
print("Gripper max error at step:", np.argmax(gripper_error))
print("Block max error at step:", np.argmax(block_error))
print("Final gripper error:", gripper_error[-1], "m")
print("Final block error:", block_error[-1], "m")
