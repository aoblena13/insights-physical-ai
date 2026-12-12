
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

# Load an existing successful trajectory.
with np.load("results/week5/dataset/episode_060.npz") as episode:
    seed = int(episode["seed"])
    actions = episode["actions"].copy()

# Run the same trajectory in two environments.
normal = gym.make("FetchPickAndPlace-v4")
sampled = gym.make("FetchPickAndPlace-v4")

normal.reset(seed=seed)
sampled.reset(seed=seed)

sim = sampled.unwrapped
sample_times = []

# Replace one 20-step physics call with
# 20 separate single-step calls.
def recorded_physics_step(action):
    for i in range(sim.n_substeps):
        mujoco.mj_step(sim.model, sim.data)

        # Every 5 physics steps = 0.01 seconds.
        if (i + 1) % 5 == 0:
            sample_times.append(float(sim.data.time))

sim._mujoco_step = recorded_physics_step

max_position_difference = 0.0
max_velocity_difference = 0.0

for action in actions:
    normal.step(action)
    sampled.step(action)

    a = normal.unwrapped.data
    b = sampled.unwrapped.data

    max_position_difference = max(
        max_position_difference,
        float(np.max(np.abs(a.qpos - b.qpos)))
    )

    max_velocity_difference = max(
        max_velocity_difference,
        float(np.max(np.abs(a.qvel - b.qvel)))
    )

sample_intervals = np.diff(sample_times)

print("\nSENSOR SAMPLING TEST")
print("-----------------------------")
print("Robot actions:", len(actions))
print("Sensor samples:", len(sample_times))
print("Average sample interval:", sample_intervals.mean())
print("Effective sample rate:", 1 / sample_intervals.mean())
print("Maximum qpos difference:", max_position_difference)
print("Maximum qvel difference:", max_velocity_difference)

if max(max_position_difference, max_velocity_difference) < 1e-8:
    print("Trajectory preservation: PASSED")
else:
    print("Trajectory preservation: FAILED")

normal.close()
sampled.close()
