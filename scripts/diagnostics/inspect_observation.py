import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4")

observation, info = env.reset(seed=42)

action = [0.5, 0.0, 0.0, 0.0]
obs = observation["observation"]
previous_x = obs[0]

for step in range(5):
    observation, reward, terminated, truncated, info = env.step(action)
    obs = observation["observation"]

    current_x = obs[0]
    calculated_vx = (current_x - previous_x) / 0.04

    print("Calculated velocity:", calculated_vx)
    print("Simulator velocity:", obs[20] / 0.04)

    print("Step", step + 1)
    print("Gripper position:", obs[0:3])
    print("Simulator gripper velocity:", obs[20:23])
    
    previous_x = current_x

env.close()
print("dt:", env.unwrapped.dt)