import gymnasium as gym
import gymnasium_robotics
import numpy as np
import cv2
import time

# Register robotics environments
gym.register_envs(gymnasium_robotics)

# Load our 100 benchmark actions
actions = np.load("results/benchmark_actions.npy")

print(f"Loaded benchmark actions: {len(actions)}")

# Create MuJoCo environment
env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

# Reset to the same starting conditions
observation, info = env.reset(seed=42)

print("Simulator initialized successfully.")

# Get the first simulation image
frame = env.render()

# Convert RGB to BGR for OpenCV
frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

# Create a resizable window
cv2.namedWindow("INSIGHTS Benchmark", cv2.WINDOW_NORMAL)

# Display the simulator at a larger resolution
cv2.resizeWindow("INSIGHTS Benchmark", 900, 900)

# Add a visible benchmark label
cv2.rectangle(frame, (10, 10), (270, 80), (0, 0, 0), -1)

cv2.putText(
    frame,
    "BENCHMARK READY",
    (20, 38),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (0, 255, 0),
    2
)

cv2.putText(
    frame,
    "STEP: 000 / 100",
    (20, 65),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (255, 255, 255),
    2
)

# Display the labeled frame
cv2.imshow("INSIGHTS Benchmark", frame)
print("Simulator window opened.")
print("Press any key in the simulator window to close.")

# ----------------------------------
# WAIT FOR USER TO START
# ----------------------------------

print("Window ready.")
print("Start INSIGHTS recording.")
print("Press SPACE in the simulator window to begin.")

while True:
    key = cv2.waitKey(30) & 0xFF

    if key == 32:  # Spacebar
        break

    if key == 27:  # Escape
        cv2.destroyAllWindows()
        env.close()
        raise SystemExit

# ----------------------------------
# RUN BENCHMARK
# ----------------------------------

print("BENCHMARK START")

benchmark_start = time.perf_counter()
timestamps = []

for step, action in enumerate(actions, start=1):

    observation, reward, terminated, truncated, info = env.step(action)

    frame = env.render()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Draw benchmark information
    cv2.rectangle(frame, (10, 10), (270, 80), (0, 0, 0), -1)

    cv2.putText(
        frame,
        "BENCHMARK RUNNING",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"STEP: {step:03d} / {len(actions):03d}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.imshow("INSIGHTS Benchmark", frame)

    # Process window events
    cv2.waitKey(1)

    timestamps.append(time.perf_counter() - benchmark_start)

    # Target approximately 25 updates per second
    time.sleep(0.04)

    if terminated or truncated:
        break

benchmark_duration = time.perf_counter() - benchmark_start

print("BENCHMARK END")
print(f"Actions executed: {step}")
print(f"Duration: {benchmark_duration:.4f} seconds")

# Save benchmark timing data
import os

os.makedirs("results", exist_ok=True)

np.savetxt(
    "results/benchmark_timestamps.csv",
    np.column_stack((
        np.arange(1, len(timestamps) + 1),
        timestamps
    )),
    delimiter=",",
    header="step,timestamp_seconds",
    comments="",
    fmt=["%d", "%.6f"]
)

print("Timestamps saved to results/benchmark_timestamps.csv")

# ----------------------------------
# DISPLAY END MARKER
# ----------------------------------

cv2.rectangle(frame, (10, 10), (270, 80), (0, 0, 0), -1)

cv2.putText(
    frame,
    "BENCHMARK END",
    (20, 38),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (0, 255, 0),
    2
)

cv2.imshow("INSIGHTS Benchmark", frame)

# Keep final frame visible for 3 seconds
end_time = time.perf_counter() + 3

while time.perf_counter() < end_time:
    cv2.waitKey(30)

# ----------------------------------
# CLEANUP
# ----------------------------------

cv2.destroyAllWindows()
env.close()