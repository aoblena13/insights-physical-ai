import gymnasium as gym
import gymnasium_robotics
import numpy as np
import matplotlib.pyplot as plt

from src.sensors.sampling import SensorSampler


# -------------------------
# Environment setup
# -------------------------

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4")
mujoco_env = env.unwrapped


# -------------------------
# Sensor setup
# -------------------------

sample_rates = (100, 50, 25, 10, 5)

samplers = {
    rate: SensorSampler(rate)
    for rate in sample_rates
}

measurements = {
    rate: []
    for rate in sample_rates
}

# -------------------------
# Robot action
# -------------------------

action = np.array([1.0, 0.0, 0.0, 0.0])

mujoco_env._set_action(action)

start_time = mujoco_env.data.time


# -------------------------
# Run 500 MuJoCo physics steps
# -------------------------

for _ in range(500):

    # Advance the real MuJoCo simulation by one physics step
    mujoco_env._mujoco.mj_step(
        mujoco_env.model,
        mujoco_env.data,
        nstep=1
    )

    # Calculate time since this experiment started
    current_time = mujoco_env.data.time - start_time

    # Check whether each sensor should take a measurement
    for rate, sampler in samplers.items():

        if sampler.should_sample(current_time):

            # Read the gripper's X position from MuJoCo
            gripper_x = mujoco_env.data.site_xpos[
                mujoco_env.model.site("robot0:grip").id
            ][0]

            # Store the sensor measurement
            measurements[rate].append(
                {
                    "timestamp": round(current_time, 3),
                    "gripper_x": gripper_x
                }
            )


# -------------------------
# Check measurement counts
# -------------------------

for rate in sample_rates:
    print(
        rate,
        "Hz:",
        len(measurements[rate]),
        "measurements"
    )

# -------------------------
# Plot sampling comparison
# -------------------------

for rate in sample_rates:

    timestamps = [
        measurement["timestamp"]
        for measurement in measurements[rate]
    ]

    gripper_x = [
        measurement["gripper_x"]
        for measurement in measurements[rate]
    ]

    plt.plot(
        timestamps,
        gripper_x,
        marker="o",
        label=f"{rate} Hz"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Gripper X Position (meters)")
plt.title("Effect of Sensor Sampling Rate")
plt.legend()
plt.grid()

plt.savefig("results/sampling_rate_comparison.png")
plt.show()

# -------------------------
# Cleanup
# -------------------------

env.close()