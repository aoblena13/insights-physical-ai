
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

folder = Path("results/week6")
folder.mkdir(parents=True, exist_ok=True)

# Load our original episode
with np.load("results/week5/dataset/episode_002.npz") as ep:
    observations = ep["observations"].copy()
    seed = int(ep["seed"])

# Get the gripper's actual XYZ trajectory
positions = observations[:, 0:3]

# Retrieve simulation time per step
env = gym.make("FetchPickAndPlace-v4")
env.reset(seed=seed)

dt = float(env.unwrapped.dt)
env.close()

# Estimate velocity and acceleration
velocity = np.gradient(
    positions, dt, axis=0
)

acceleration = np.gradient(
    velocity, dt, axis=0
)

# Add simulated measurement noise
rng = np.random.default_rng(42)

NOISE_STD = 0.05  # m/s^2

imu_acceleration = acceleration + rng.normal(
    0,
    NOISE_STD,
    acceleration.shape
)

# Save the virtual acceleration data
output = folder / "virtual_imu.npz"

np.savez_compressed(
    output,
    seed=seed,
    dt=dt,
    acceleration=imu_acceleration,
    noise_std=NOISE_STD
)

print("\nWEEK 6 - VIRTUAL IMU")
print("--------------------------------")
print("Simulation timestep:", dt, "seconds")
print("Samples generated:", len(imu_acceleration))
print("Acceleration shape:", imu_acceleration.shape)
print("Noise standard deviation:", NOISE_STD, "m/s^2")
print("Saved:", output)
