import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="human",
    max_episode_steps=100,
)

observation, info = env.reset(seed=42)

print("Action space:", env.action_space)
print("Observation space:", env.observation_space)
print("Observation keys:", observation.keys())

for step in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()

env.close()