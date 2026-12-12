import cv2
import numpy as np
import os


# ============================================================
# FILE
# ============================================================

VIDEO_FILE = "results/insights_benchmark.mp4"


# ============================================================
# EXPERIMENT INFORMATION
# ============================================================

# Our controlled simulator experiment used 100 steps/actions.
EXPECTED_FRAMES = 100

# Nominal simulator control rate
SIMULATOR_RATE_HZ = 25.0

# Expected recording rate from the Insights video
EXPECTED_RECORDING_FPS = 30.0


# ============================================================
# SIMULATION INTERVAL
# ============================================================

# Approximate beginning and end of the simulation in the
# Insights recording.

START_FRAME = 416
END_FRAME = 606


# ============================================================
# OPEN VIDEO
# ============================================================

video = cv2.VideoCapture(VIDEO_FILE)

if not video.isOpened():
    raise RuntimeError(
        f"Could not open video: {VIDEO_FILE}"
    )


# ============================================================
# VIDEO METADATA
# ============================================================

fps = video.get(cv2.CAP_PROP_FPS)
total_frames = int(
    video.get(cv2.CAP_PROP_FRAME_COUNT)
)

width = int(
    video.get(cv2.CAP_PROP_FRAME_WIDTH)
)

height = int(
    video.get(cv2.CAP_PROP_FRAME_HEIGHT)
)


# ============================================================
# BASIC VIDEO INFORMATION
# ============================================================

print()
print("========================================")
print("RECORDING ANALYSIS")
print("========================================")

print()
print("Video:", VIDEO_FILE)

print()
print("VIDEO METADATA")
print("----------------------------------------")
print("Total frames:", total_frames)
print("Encoded FPS:", fps)
print("Resolution:", f"{width} x {height}")


# ============================================================
# ENTIRE VIDEO DURATION
# ============================================================

if fps > 0:

    entire_duration = total_frames / fps

else:

    entire_duration = 0


print(
    "Entire video duration:",
    round(entire_duration, 4),
    "seconds"
)


# ============================================================
# SIMULATION FRAME COUNT
# ============================================================

simulation_frame_count = (
    END_FRAME - START_FRAME + 1
)


print()
print("SIMULATION INTERVAL")
print("----------------------------------------")

print(
    "Start frame:",
    START_FRAME
)

print(
    "End frame:",
    END_FRAME
)

print(
    "Captured video frames:",
    simulation_frame_count
)


# ============================================================
# SIMULATION DURATION
# ============================================================

if fps > 0:

    simulation_duration = (
        simulation_frame_count / fps
    )

else:

    simulation_duration = 0


print(
    "Approx. simulation video duration:",
    round(simulation_duration, 4),
    "seconds"
)


# ============================================================
# EFFECTIVE FPS
# ============================================================

if simulation_duration > 0:

    effective_fps = (
        simulation_frame_count /
        simulation_duration
    )

else:

    effective_fps = 0


print()
print("FRAME RATE")
print("----------------------------------------")

print(
    "Expected recording FPS:",
    EXPECTED_RECORDING_FPS
)

print(
    "Measured effective FPS:",
    round(effective_fps, 4)
)

print(
    "Simulator nominal rate:",
    SIMULATOR_RATE_HZ,
    "Hz"
)


# ============================================================
# EXPECTED FRAME INTERVAL
# ============================================================

expected_interval = (
    1.0 / EXPECTED_RECORDING_FPS
)


print()
print("TIMING")
print("----------------------------------------")

print(
    "Expected frame interval:",
    round(expected_interval * 1000, 4),
    "ms"
)


# ============================================================
# READ SIMULATION FRAMES
# ============================================================

video.set(
    cv2.CAP_PROP_POS_FRAMES,
    START_FRAME
)


frame_times = []
frame_numbers = []

current_frame = START_FRAME


while current_frame <= END_FRAME:

    success, frame = video.read()

    if not success:
        break

    # OpenCV's reported position after reading
    # gives us the video timestamp in milliseconds.
    timestamp_ms = video.get(
        cv2.CAP_PROP_POS_MSEC
    )

    frame_times.append(
        timestamp_ms / 1000.0
    )

    frame_numbers.append(
        current_frame
    )

    current_frame += 1


video.release()


# ============================================================
# FRAME TIMING ANALYSIS
# ============================================================

if len(frame_times) >= 2:

    timestamps = np.array(frame_times)

    intervals = np.diff(timestamps)

    mean_interval = np.mean(intervals)
    median_interval = np.median(intervals)
    std_interval = np.std(intervals)

    min_interval = np.min(intervals)
    max_interval = np.max(intervals)

    percentile_95 = np.percentile(
        intervals,
        95
    )

    measured_duration = (
        timestamps[-1] - timestamps[0]
    )

    measured_effective_fps = (
        (len(timestamps) - 1) /
        measured_duration
        if measured_duration > 0
        else 0
    )


    print()
    print("FRAME TIMING RESULTS")
    print("----------------------------------------")

    print(
        "Frames successfully read:",
        len(frame_times)
    )

    print(
        "Measured duration:",
        round(measured_duration, 6),
        "seconds"
    )

    print(
        "Mean frame interval:",
        round(mean_interval * 1000, 4),
        "ms"
    )

    print(
        "Median frame interval:",
        round(median_interval * 1000, 4),
        "ms"
    )

    print(
        "Standard deviation:",
        round(std_interval * 1000, 4),
        "ms"
    )

    print(
        "95th percentile:",
        round(percentile_95 * 1000, 4),
        "ms"
    )

    print(
        "Minimum interval:",
        round(min_interval * 1000, 4),
        "ms"
    )

    print(
        "Maximum interval:",
        round(max_interval * 1000, 4),
        "ms"
    )

    print(
        "Timestamp-based effective FPS:",
        round(measured_effective_fps, 4)
    )


# ============================================================
# COMPARISON TO EXPECTED SIMULATOR OUTPUT
# ============================================================

print()
print("SIMULATOR VS. CAPTURE")
print("----------------------------------------")

print(
    "Expected simulator steps:",
    EXPECTED_FRAMES
)

print(
    "Captured video frames in interval:",
    simulation_frame_count
)

print(
    "Capture frames per simulator step:",
    round(
        simulation_frame_count /
        EXPECTED_FRAMES,
        3
    )
)


# ============================================================
# SAVE SIMPLE SUMMARY
# ============================================================

summary_file = (
    "results/recording_analysis.txt"
)


with open(
    summary_file,
    "w"
) as f:

    f.write(
        "DAY 5 RECORDING ANALYSIS\n"
    )

    f.write(
        "========================\n\n"
    )

    f.write(
        f"Video: {VIDEO_FILE}\n"
    )

    f.write(
        f"Expected simulator frames: "
        f"{EXPECTED_FRAMES}\n"
    )

    f.write(
        f"Captured video frames: "
        f"{simulation_frame_count}\n"
    )

    f.write(
        f"Encoded FPS: {fps:.4f}\n"
    )

    f.write(
        f"Resolution: {width} x {height}\n"
    )

    f.write(
        f"Entire video duration: "
        f"{entire_duration:.4f} s\n"
    )

    f.write(
        f"Simulation interval duration: "
        f"{simulation_duration:.4f} s\n"
    )

    if len(frame_times) >= 2:

        f.write(
            f"Measured duration: "
            f"{measured_duration:.6f} s\n"
        )

        f.write(
            f"Mean frame interval: "
            f"{mean_interval * 1000:.4f} ms\n"
        )

        f.write(
            f"Median frame interval: "
            f"{median_interval * 1000:.4f} ms\n"
        )

        f.write(
            f"Standard deviation: "
            f"{std_interval * 1000:.4f} ms\n"
        )

        f.write(
            f"95th percentile: "
            f"{percentile_95 * 1000:.4f} ms\n"
        )

        f.write(
            f"Minimum interval: "
            f"{min_interval * 1000:.4f} ms\n"
        )

        f.write(
            f"Maximum interval: "
            f"{max_interval * 1000:.4f} ms\n"
        )

        f.write(
            f"Timestamp-based effective FPS: "
            f"{measured_effective_fps:.4f}\n"
        )


print()
print("Summary saved to:")
print(summary_file)

print()
print("========================================")
print("ANALYSIS COMPLETE")
print("========================================")