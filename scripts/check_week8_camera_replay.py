
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

gym.register_envs(gymnasium_robotics)

episode = "episode_060"

with np.load(
    f"results/week5/dataset/{episode}.npz"
) as f:
    seed = int(f["seed"])
    actions = f["actions"].copy()

truth = pd.read_csv(
    f"results/week8/camera_angle/{episode}/ground_truth.csv"
).sort_values("step")

expected = truth[["x", "y", "z"]].to_numpy()

env = gym.make("FetchPickAndPlace-v4")
obs, _ = env.reset(seed=seed)

errors = []

for step in range(len(actions) + 1):

    if step > 0:
        obs, _, _, _, _ = env.step(actions[step - 1])

    actual = obs["observation"][:3]

    error_mm = np.linalg.norm(
        actual - expected[step]
    ) * 1000

    errors.append(error_mm)

env.close()

print("\nNORMAL REPLAY VS WEEK 8 CAMERA DATA")
print("-----------------------------------")

for step in [0, 1, 2, 5, 10, len(actions)]:
    print(
        f"Step {step:3d}: "
        f"{errors[step]:.4f} mm difference"
    )

print(f"Maximum difference: {max(errors):.4f} mm")
print(f"Average difference: {np.mean(errors):.4f} mm")
