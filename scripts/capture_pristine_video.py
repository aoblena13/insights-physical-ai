import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import numpy as np
import os


# -------------------------
# Environment setup
# -------------------------

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)


# -------------------------
# Load benchmark actions
# -------------------------

actions = np.load("results/benchmark_actions.npy")

print("Loaded actions:", len(actions))


# -------------------------
# Reset environment
# -------------------------

observation, info = env.reset(seed=42)


# -------------------------
# Capture reference frames
# -------------------------

reference_dir = "results/reference_frames"
os.makedirs(reference_dir, exist_ok=True)

frames = []

for step, action in enumerate(actions, start=1):

    observation, reward, terminated, truncated, info = env.step(action)

    # Capture original RGB image
    frame = env.render()

    # Save lossless PNG
    output_path = os.path.join(
        reference_dir,
        f"frame_{step:03d}.png"
    )

    imageio.imwrite(output_path, frame)

    # Keep frame for MP4 creation
    frames.append(frame)

    if terminated or truncated:
        if step < len(actions):
            raise RuntimeError(
                f"Benchmark ended early at step {step}"
            )

print(f"Saved {len(frames)} reference frames")

# -------------------------
# Save video
# -------------------------

os.makedirs("results", exist_ok=True)

output_file = "results/pristine_benchmark.mp4"

imageio.mimsave(
    output_file,
    frames,
    fps=25
)


# -------------------------
# Cleanup
# -------------------------

env.close()

print("Saved:", output_file)
print("Frames:", len(frames))