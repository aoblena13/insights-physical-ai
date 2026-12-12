import gymnasium as gym
import gymnasium_robotics
import numpy as np
import os

# -------------------------
# Environment setup
# -------------------------

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4"
)

# -------------------------
# Create deterministic
# action sequence
# -------------------------

env.reset(seed=42)
env.action_space.seed(42)

actions = []

for _ in range(100):
    action = env.action_space.sample()
    actions.append(action.copy())

actions = np.array(actions)

# -------------------------
# Save action sequence
# -------------------------

os.makedirs("results", exist_ok=True)

output_file = "results/benchmark_actions.npy"

np.save(output_file, actions)

# -------------------------
# Cleanup
# -------------------------

env.close()

print("Saved:", output_file)
print("Actions:", len(actions))
print("Shape:", actions.shape)