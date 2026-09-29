import gymnasium as gym
import gymnasium_robotics
import numpy as np


# ============================================================
# 1. SET UP ENVIRONMENT
# ============================================================

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    max_episode_steps=100,
)


# ============================================================
# 2. DEFINE TEST SETTINGS
# ============================================================

seeds = [42, 43, 44, 45]

# Same deterministic action for every test
action = np.array([0.5, 0.0, 0.0, 0.0])


# ============================================================
# 3. RUN REPRODUCIBILITY TEST
# ============================================================

for seed in seeds:
    observation, info = env.reset(seed=seed)

    # Record initial conditions
    obs = observation["observation"]

    initial_block = obs[3:6].copy()
    initial_goal = observation["desired_goal"].copy()

    # Apply the exact same action for 50 steps
    for step in range(50):
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            break

    # Record final gripper position
    final_gripper = observation["observation"][0:3].copy()

    print("Seed:", seed)
    print("Initial block:", initial_block)
    print("Initial goal:", initial_goal)
    print("Action:", action)
    print("Final gripper:", final_gripper)
    print()


# ============================================================
# 4. CLEAN UP
# ============================================================

env.close()