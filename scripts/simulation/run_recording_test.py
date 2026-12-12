import gymnasium as gym
import gymnasium_robotics
import numpy as np
import cv2
import time
import csv
from pathlib import Path

gym.register_envs(gymnasium_robotics)

# Paths
OUTPUT_DIR = Path("results/recording_test")
FRAMES_DIR = OUTPUT_DIR / "reference_frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# Load benchmark
actions = np.load("results/benchmark_actions.npy")

# Create simulator
env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

env.reset(seed=42)

WINDOW_NAME = "INSIGHTS Recording Test"

# Fixed window size and position
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 480, 480)
cv2.moveWindow(WINDOW_NAME, 100, 100)


def prepare_frame(image, frame_id, status):
    """Add a unique ID and status to the simulator image."""

    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    cv2.rectangle(
        frame, (5, 5), (260, 75),
        (0, 0, 0), -1
    )

    cv2.putText(
        frame, status,
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame, f"FRAME: {frame_id:03d}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return frame


# Show READY screen
ready_frame = prepare_frame(env.render(), 0, "READY")
cv2.imshow(WINDOW_NAME, ready_frame)

print("Start INSIGHTS recording.")
print("Press SPACE in the simulator window to begin.")

while True:
    key = cv2.waitKey(30) & 0xFF

    if key == 32:
        break

    if key == 27:
        cv2.destroyAllWindows()
        env.close()
        raise SystemExit


# Run recording test
records = []
start_time = time.perf_counter()

for frame_id, action in enumerate(actions, start=1):

    _, _, terminated, truncated, _ = env.step(action)

    image = env.render()
    frame = prepare_frame(image, frame_id, "RUNNING")

    # Save the exact image passed to OpenCV
    cv2.imwrite(
        str(FRAMES_DIR / f"frame_{frame_id:03d}.png"),
        frame
    )

    cv2.imshow(WINDOW_NAME, frame)
    cv2.waitKey(1)

    timestamp = time.perf_counter() - start_time
    records.append((frame_id, timestamp))

    time.sleep(0.04)

    if terminated or truncated:
        break


# Show END screen
end_frame = prepare_frame(env.render(), frame_id, "END")
cv2.imshow(WINDOW_NAME, end_frame)

with open(OUTPUT_DIR / "frame_timestamps.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["frame_id", "display_call_time_seconds"])
    writer.writerows(records)

print(f"Generated {len(records)} source frames.")
print(f"Saved reference images to {FRAMES_DIR}")
print(f"Saved timestamps to {OUTPUT_DIR / 'frame_timestamps.csv'}")

# Keep END screen visible
end_time = time.perf_counter() + 3

while time.perf_counter() < end_time:
    cv2.waitKey(30)

cv2.destroyAllWindows()
env.close()