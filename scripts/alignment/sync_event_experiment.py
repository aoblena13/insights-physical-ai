import gymnasium as gym
import gymnasium_robotics
import numpy as np
import time


# -------------------------
# Environment setup
# -------------------------

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="human",
    width=1152,
    height=720
)


# -------------------------
# Load benchmark actions
# -------------------------

actions = np.load("results/benchmark_actions.npy")

print("Loaded actions:", len(actions))


# -------------------------
# Reset environment
# -------------------------

observation, info = env.reset(seed=42)
env.render()


# -------------------------
# Timing settings
# -------------------------

sample_rate = 25
dt = 1.0 / sample_rate

num_steps = len(actions)
sync_step = 50


# -------------------------
# Give us time to prepare
# -------------------------

print("You have 10 seconds to maximize and position the window.")
time.sleep(10)

print("Simulation starting...")


# -------------------------
# Get target site
# -------------------------

model = env.unwrapped.model

# target0 is site 0
original_color = model.site_rgba[0].copy()

# Bright synchronization color
sync_color = [1.0, 0.0, 1.0, 1.0]


# -------------------------
# Run simulation
# -------------------------

wall_start = time.perf_counter()

print()
print("================================")
print("SIMULATION START")
print("================================")
print()


for step, action in enumerate(actions):

    observation, reward, terminated, truncated, info = env.step(action)


    # -------------------------
    # Create synchronization event
    # -------------------------

    if step == sync_step:

        simulation_time = step * dt
        wall_time = time.perf_counter() - wall_start

        print()
        print("================================")
        print("SYNC EVENT")
        print("Step:", step)
        print("Nominal simulation time:", simulation_time, "seconds")
        print("Actual wall-clock time:", round(wall_time, 4), "seconds")
        print("================================")
        print()

        # Change target0 to bright magenta
        model.site_rgba[0] = sync_color

        # Explicitly render the changed scene
        env.render()

        # Keep the marker visible for 0.5 seconds
        time.sleep(0.5)

        # Restore original appearance
        model.site_rgba[0] = original_color

        # Render again
        env.render()


    else:

        time.sleep(dt)


    if terminated or truncated:

        observation, info = env.reset(seed=42)


# -------------------------
# Keep window open
# -------------------------

print("Simulation complete.")
print("Keeping window open for 2 seconds.")

time.sleep(2)

env.close()