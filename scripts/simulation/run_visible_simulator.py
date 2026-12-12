import gymnasium as gym
import gymnasium_robotics
import numpy as np
import time
import csv
import cv2

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="human",
    max_episode_steps=100
)

actions = np.load("results/benchmark_actions.npy")

# ----------------------------------
# INITIALIZE FRAME LOG
# ----------------------------------

log_file = open("results/recording_test/frame_log.csv", "w", newline="")
csv_writer = csv.writer(log_file)

csv_writer.writerow([
    "frame_id",
    "sim_timestamp_seconds"
])

# ----------------------------------
# COUNTER WINDOW
# ----------------------------------

counter_img = np.zeros((220, 900, 3), dtype=np.uint8)

cv2.namedWindow("Frame Counter", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Frame Counter", 900, 220)

# ----------------------------------
# INITIAL SIM RESET
# ----------------------------------

observation, info = env.reset(seed=42)

# ----------------------------------
# WARM-UP PHASE
# ----------------------------------

print("Warming up MuJoCo...")
print("Maximize both the simulator window and Frame Counter window.")
print("Ensure your recorder captures BOTH windows.")

for i in range(75):
    neutral_action = np.zeros(env.action_space.shape)
    env.step(neutral_action)
    time.sleep(0.04)

print("Warm-up complete.")

# ----------------------------------
# RESET BEFORE BENCHMARK
# ----------------------------------

observation, info = env.reset(seed=42)

print("BENCHMARK START")

benchmark_start = time.perf_counter()

actions_executed = 0

for frame_id, action in enumerate(actions):

    frame_timestamp = time.perf_counter()

    csv_writer.writerow([
        frame_id,
        frame_timestamp
    ])

    counter_img[:] = 0

    cv2.putText(
        counter_img,
        f"FRAME {frame_id:06d}",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.5,
        (255, 255, 255),
        5,
        cv2.LINE_AA,
    )

    cv2.imshow("Frame Counter", counter_img)
    cv2.waitKey(1)

    observation, reward, terminated, truncated, info = env.step(action)

    actions_executed += 1

    time.sleep(0.04)

    if terminated or truncated:
        print(f"Episode ended at action {actions_executed}")
        print(f"Terminated: {terminated}, Truncated: {truncated}")
        break

benchmark_end = time.perf_counter()

elapsed_time = benchmark_end - benchmark_start

print(f"Actual benchmark duration: {elapsed_time:.4f} seconds")
print(f"Actions executed: {actions_executed}")
print(f"Actions expected: {len(actions)}")
print("BENCHMARK END")

log_file.close()

print("Frame log saved to results/recording_test/frame_log.csv")

time.sleep(5)

cv2.destroyAllWindows()
env.close()