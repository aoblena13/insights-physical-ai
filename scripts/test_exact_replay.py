
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from pathlib import Path

from src.sim.controller import OracleController

# Register robotics environments
gym.register_envs(gymnasium_robotics)

SEED = 1001
MAX_STEPS = 100

OUTPUT = Path("results/week5")
OUTPUT.mkdir(parents=True, exist_ok=True)


def make_env():
    env = gym.make(
        "FetchPickAndPlace-v4",
        max_episode_steps=MAX_STEPS
    )

    # Match our Day 3 table-only task
    env.unwrapped.target_in_the_air = False

    return env


def get_positions(obs):
    """Get gripper and block positions."""
    state = obs["observation"]

    return np.concatenate([
        state[0:3],
        state[3:6]
    ]).copy()


# ==========================================
# RUN 1: Record original episode
# ==========================================

print("\nRUN 1 - RECORD ORIGINAL EPISODE")
print("--------------------------------")

env = make_env()
obs, info = env.reset(seed=SEED)

controller = OracleController()

initial_positions = get_positions(obs)

recorded_actions = []
original_positions = [initial_positions]

try:
    for step in range(MAX_STEPS):

        action = controller.get_action(obs)

        recorded_actions.append(action.copy())

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        original_positions.append(get_positions(obs))

        if controller.phase == "done":
            break

        if controller.failed or terminated or truncated:
            break

    original_success = bool(info["is_success"])

finally:
    env.close()


recorded_actions = np.array(recorded_actions)
original_positions = np.array(original_positions)

np.save(
    OUTPUT / "replay_actions.npy",
    recorded_actions
)

np.save(
    OUTPUT / "original_positions.npy",
    original_positions
)

print("Seed:", SEED)
print("Actions recorded:", len(recorded_actions))
print("Original success:", original_success)


# ==========================================
# RUN 2: Replay the saved actions
# ==========================================

print("\nRUN 2 - REPLAY RECORDED ACTIONS")
print("--------------------------------")

env = make_env()
obs, info = env.reset(seed=SEED)

replay_positions = [get_positions(obs)]

# Load actions from disk
actions = np.load(
    OUTPUT / "replay_actions.npy"
)

try:
    for action in actions:

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        replay_positions.append(get_positions(obs))

    replay_success = bool(info["is_success"])

finally:
    env.close()


replay_positions = np.array(replay_positions)

np.save(
    OUTPUT / "replay_positions.npy",
    replay_positions
)

print("Actions replayed:", len(actions))
print("Replay success:", replay_success)


# ==========================================
# RUN 3: Compare trajectories
# ==========================================

print("\nEXACT REPLAY COMPARISON")
print("--------------------------------")

# Columns 0:3 = gripper XYZ
# Columns 3:6 = block XYZ

gripper_errors = np.linalg.norm(
    original_positions[:, 0:3]
    - replay_positions[:, 0:3],
    axis=1
)

block_errors = np.linalg.norm(
    original_positions[:, 3:6]
    - replay_positions[:, 3:6],
    axis=1
)

max_gripper_error = np.max(gripper_errors)
max_block_error = np.max(block_errors)

mean_gripper_error = np.mean(gripper_errors)
mean_block_error = np.mean(block_errors)

TOLERANCE = 1e-6

trajectories_match = (
    max_gripper_error < TOLERANCE
    and max_block_error < TOLERANCE
)

print("Original states:", len(original_positions))
print("Replay states:", len(replay_positions))

print(
    f"Max gripper error: "
    f"{max_gripper_error:.10f} m"
)

print(
    f"Max block error: "
    f"{max_block_error:.10f} m"
)

print(
    f"Mean gripper error: "
    f"{mean_gripper_error:.10f} m"
)

print(
    f"Mean block error: "
    f"{mean_block_error:.10f} m"
)

print("Tolerance:", TOLERANCE, "m")

print(
    "Result:",
    "PASS" if trajectories_match else "FAIL"
)

print("\nSaved files to:", OUTPUT)
