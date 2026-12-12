
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import cv2
import time

# Register robotics environments
gym.register_envs(gymnasium_robotics)

# -------------------------
# Configuration
# -------------------------

ACTIONS_FILE = "results/benchmark_actions.npy"
SEED = 42
SIM_FPS = 25
STEP_DURATION = 1.0 / SIM_FPS

WINDOW_NAME = "INSIGHTS Day 5 Benchmark"

# -------------------------
# Load benchmark actions
# -------------------------

actions = np.load(ACTIONS_FILE)
total_steps = len(actions)

print(f"Loaded {total_steps} benchmark actions")

# -------------------------
# Create simulator
# -------------------------

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=total_steps
)

observation, info = env.reset(seed=SEED)

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(WINDOW_NAME, 800, 800)

# -------------------------
# Ready screen
# -------------------------

print("Start recording in INSIGHTS.")
print("Press SPACE in the simulator window to begin.")

while True:
    frame = env.render()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    cv2.putText(
        frame,
        "READY - PRESS SPACE",
        (25, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(30) & 0xFF

    if key == 32:
        break

    if key == 27:
        env.close()
        cv2.destroyAllWindows()
        raise SystemExit("Cancelled")

# -------------------------
# Replay benchmark
# -------------------------

print("Benchmark started")

start_time = time.perf_counter()

for step, action in enumerate(actions, start=1):

    # Target time for this step
    target_time = start_time + (step - 1) * STEP_DURATION

    while time.perf_counter() < target_time:
        time.sleep(0.001)

    observation, reward, terminated, truncated, info = env.step(action)

    frame = env.render()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Visible step counter
    cv2.putText(
        frame,
        f"STEP: {step:03d} / {total_steps:03d}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow(WINDOW_NAME, frame)
    cv2.waitKey(1)

    if terminated or truncated:
        if step < total_steps:
            raise RuntimeError(
                f"Benchmark ended early at step {step}"
            )

end_time = time.perf_counter()

# -------------------------
# Results
# -------------------------

duration = end_time - start_time
actual_rate = total_steps / duration

print("\nBENCHMARK COMPLETE")
print("-------------------------")
print(f"Steps: {total_steps}")
print(f"Target rate: {SIM_FPS} Hz")
print(f"Elapsed time: {duration:.3f} s")
print(f"Average step rate: {actual_rate:.2f} Hz")

# -------------------------
# Finished screen
# -------------------------

print("Stop recording in INSIGHTS.")
print("Press ESC to close simulator.")

while True:
    frame = env.render()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    cv2.putText(
        frame,
        "BENCHMARK COMPLETE",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"STEPS: {total_steps}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

env.close()
cv2.destroyAllWindows()
