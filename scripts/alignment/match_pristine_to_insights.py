import cv2
import numpy as np
import pandas as pd
import os


# ============================================================
# FILES
# ============================================================

PRISTINE_VIDEO = "results/pristine_benchmark.mp4"

# Change this to the actual location of your Insights video
INSIGHTS_VIDEO = "results/insights_benchmark.mp4"

OUTPUT_FILE = "results/frame_matching.csv"


# ============================================================
# INSIGHTS SIMULATION INTERVAL
# ============================================================

# These are the approximate frame boundaries we identified
# from the Insights recording.

INSIGHTS_START_FRAME = 416
INSIGHTS_END_FRAME = 606

# ============================================================
# MUJOCO WINDOW CROP
# ============================================================

# These coordinates define the simulator portion
# of the Insights desktop recording.
#
# Format:
# LEFT, TOP, RIGHT, BOTTOM

CROP_LEFT = 98
CROP_TOP = 144
CROP_RIGHT = 763
CROP_BOTTOM = 555

# ============================================================
# COMPARISON SETTINGS
# ============================================================

# All frames are resized to this size before comparison.
COMPARE_WIDTH = 320
COMPARE_HEIGHT = 200


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_frame(frame, crop=False):
    """
    Prepare a frame for comparison.

    For Insights frames:
    1. Crop to the MuJoCo window.
    2. Mask the MuJoCo information menu.
    3. Resize for comparison.
    """

    if crop:
        frame = frame[
            CROP_TOP:CROP_BOTTOM,
            CROP_LEFT:CROP_RIGHT
        ]

        # Mask the MuJoCo information/menu overlay.
        # This prevents the overlay from affecting the
        # comparison with the pristine simulator.
        menu_height = 190
        menu_width = 300

        frame[
            0:menu_height,
            0:menu_width
        ] = 0

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize both videos to the same comparison size
    gray = cv2.resize(
        gray,
        (COMPARE_WIDTH, COMPARE_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # Normalize brightness
    gray = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return gray.astype(np.float32)

# ============================================================
# SIMILARITY MEASURE
# ============================================================

def similarity_score(frame_a, frame_b):
    """
    Compare two normalized grayscale images.

    Returns a score from approximately 0 to 1.

    1.0 = extremely similar
    0.0 = very different
    """

    a = frame_a.flatten()
    b = frame_b.flatten()

    # Remove mean brightness
    a = a - np.mean(a)
    b = b - np.mean(b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    correlation = np.dot(a, b) / denominator

    # Convert correlation from [-1, 1] to [0, 1]
    score = (correlation + 1.0) / 2.0

    return float(score)


# ============================================================
# LOAD PRISTINE VIDEO
# ============================================================

print()
print("Loading pristine video...")

pristine_capture = cv2.VideoCapture(PRISTINE_VIDEO)

if not pristine_capture.isOpened():
    raise RuntimeError(
        f"Could not open pristine video: {PRISTINE_VIDEO}"
    )


pristine_frames = []

while True:

    success, frame = pristine_capture.read()

    if not success:
        break

    prepared = prepare_frame(frame)

    pristine_frames.append(prepared)


pristine_capture.release()

print("Pristine frames loaded:", len(pristine_frames))


if len(pristine_frames) != 100:
    print(
        "WARNING: Expected 100 pristine frames, "
        f"but found {len(pristine_frames)}."
    )


# ============================================================
# OPEN INSIGHTS VIDEO
# ============================================================

print()
print("Loading Insights video...")

insights_capture = cv2.VideoCapture(INSIGHTS_VIDEO)

if not insights_capture.isOpened():
    raise RuntimeError(
        f"Could not open Insights video: {INSIGHTS_VIDEO}"
    )


insights_fps = insights_capture.get(cv2.CAP_PROP_FPS)
insights_total_frames = int(
    insights_capture.get(cv2.CAP_PROP_FRAME_COUNT)
)


print("Insights FPS:", insights_fps)
print("Insights total frames:", insights_total_frames)


# ============================================================
# MOVE TO SIMULATION START
# ============================================================

insights_capture.set(
    cv2.CAP_PROP_POS_FRAMES,
    INSIGHTS_START_FRAME
)


# ============================================================
# MATCH INSIGHTS FRAMES
# ============================================================

results = []

current_frame = INSIGHTS_START_FRAME

print()
print("Matching frames...")
print(
    f"Analyzing Insights frames "
    f"{INSIGHTS_START_FRAME} through {INSIGHTS_END_FRAME}"
)


while current_frame <= INSIGHTS_END_FRAME:

    success, frame = insights_capture.read()

    if not success:
        break

    prepared_insights = prepare_frame(frame, crop=True)

    best_index = -1
    best_score = -1.0

    # Compare this Insights frame against
    # every pristine simulator frame.
    for pristine_index, pristine_frame in enumerate(
        pristine_frames
    ):

        score = similarity_score(
            prepared_insights,
            pristine_frame
        )

        if score > best_score:

            best_score = score
            best_index = pristine_index


    # Time of the Insights frame
    insights_time = current_frame / insights_fps

    # Approximate simulator time represented by
    # the matched pristine frame.
    simulator_time = best_index / 25.0

    results.append(
        {
            "insights_frame": current_frame,
            "insights_time_s": insights_time,
            "matched_pristine_frame": best_index,
            "matched_simulator_time_s": simulator_time,
            "similarity": best_score
        }
    )


    if len(results) % 20 == 0:

        print(
            "Processed:",
            len(results),
            "Insights frames"
        )


    current_frame += 1


insights_capture.release()


# ============================================================
# SAVE RESULTS
# ============================================================

df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# BASIC ANALYSIS
# ============================================================

print()
print("========================================")
print("FRAME MATCHING COMPLETE")
print("========================================")

print(
    "Insights frames analyzed:",
    len(df)
)

print(
    "Results saved:",
    OUTPUT_FILE
)


if len(df) > 0:

    print()
    print("Similarity:")
    print(
        "  Mean:",
        round(df["similarity"].mean(), 4)
    )
    print(
        "  Minimum:",
        round(df["similarity"].min(), 4)
    )
    print(
        "  Maximum:",
        round(df["similarity"].max(), 4)
    )


    # --------------------------------------------------------
    # Check for backward jumps
    # --------------------------------------------------------

    matched = df["matched_pristine_frame"].to_numpy()

    backward_jumps = np.sum(
        np.diff(matched) < 0
    )

    print()
    print(
        "Backward frame jumps:",
        backward_jumps
    )


    # --------------------------------------------------------
    # Check for skipped pristine frames
    # --------------------------------------------------------

    differences = np.diff(matched)

    skipped = np.sum(
        differences > 1
    )

    print(
        "Potential skipped pristine transitions:",
        skipped
    )


    # --------------------------------------------------------
    # Count repeated matches
    # --------------------------------------------------------

    repeated = np.sum(
        differences == 0
    )

    print(
        "Repeated matched frames:",
        repeated
    )


print()
print("Done.")