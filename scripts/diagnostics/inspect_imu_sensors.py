
import gymnasium as gym
import gymnasium_robotics
import mujoco

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4")
env.reset(seed=1001)

model = env.unwrapped.model

print("\nFETCH ROBOT - AVAILABLE SENSORS")
print("--------------------------------")
print("Total sensors:", model.nsensor)

for i in range(model.nsensor):
    name = model.sensor(i).name
    sensor_type = model.sensor_type[i]

    print(
        f"Sensor {i}: {name} | "
        f"Type: {mujoco.mjtSensor(sensor_type).name}"
    )

env.close()
