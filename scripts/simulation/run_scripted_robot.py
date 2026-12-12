import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
from pathlib import Path

from src.capture.episode_recorder import EpisodeRecorder
from src.sensors.imu import VirtualIMU

# ============================================================
# 1. SET UP ENVIRONMENT
# ============================================================

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="human",
    max_episode_steps=100,
)

observation, info = env.reset(seed=42)


# ============================================================
# 2. SET UP EPISODE RECORDER
# ============================================================

recorder = EpisodeRecorder(
    experiment_id="EXP-001",
    seed=42,
    environment="FetchPickAndPlace-v4",
    control_rate_hz=25,
)

imu = VirtualIMU(dt=0.04)
# ============================================================
# 3. DEFINE ROBOT ACTION
# ============================================================

action = np.array([0.5, 0.0, 0.0, 0.0])


# ============================================================
# 4. SET UP TRAJECTORY STORAGE
# ============================================================

steps = []
times = []
x_positions = []
y_positions = []
z_positions = []
imu_rows = []

# ============================================================
# 5. RUN SIMULATION
# ============================================================

for step in range(50):
    observation, reward, terminated, truncated, info = env.step(action)

    obs = observation["observation"]
    success = bool(info.get("is_success", False))

    gripper_velocity = obs[20:23]
    gripper_angular_velocity = np.zeros(3)

    timestamp = (step + 1) * 0.04
    
    imu_measurement = imu.measure(
        timestamp,
        gripper_velocity,
        gripper_angular_velocity,
    )

    imu_rows.append(imu_measurement)

    # Record complete ground-truth data
    recorder.record_step(
        step=step + 1,
        action=action,
        observation=observation,
        reward=reward,
        success=success,
    )

    # Record simple gripper trajectory
    steps.append(step + 1)
    times.append((step + 1) * 0.04)

    x_positions.append(obs[0])
    y_positions.append(obs[1])
    z_positions.append(obs[2])

    if terminated or truncated:
        break


# ============================================================
# 6. SAVE TRAJECTORY
# ============================================================

trajectory = pd.DataFrame({
    "step": steps,
    "time": times,
    "x": x_positions,
    "y": y_positions,
    "z": z_positions,
})

trajectory.to_csv(
    "data/processed/trajectory.csv",
    index=False,
)


# ============================================================
# 7. SAVE GROUND-TRUTH DATA
# ============================================================

recorder.save()


# ============================================================
# 8. CLEAN UP
# ============================================================
imu_data = pd.DataFrame(imu_rows)

imu_output_dir = Path("data") / "raw" / "EXP-IMU-001"
imu_output_dir.mkdir(parents=True, exist_ok=True)

imu_data.to_csv(
    imu_output_dir / "imu.csv",
    index=False,
)
env.close()