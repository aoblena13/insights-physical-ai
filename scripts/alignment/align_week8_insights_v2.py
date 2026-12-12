
"""Experiment 10: align INSIGHTS v2 to pristine reference steps."""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

VIDEO = Path("results/insights_benchmark_v2.mp4")
REFERENCE = Path("results/reference_frames")
OUT = Path("results/week8/insights_vs_pristine")

OUT.mkdir(parents=True, exist_ok=True)

START_FRAME = 435
END_FRAME = 620

# Corrected simulator region from full INSIGHTS frame
X, Y, W, H = 0, 20, 1152, 658

STEPS = 100
SIZE = 120
SKIP_PENALTY = 2.0


# --------------------------------------------------
# PREPARE IMAGES FOR COMPARISON
# --------------------------------------------------

def prepare(image):

    # Resize the full simulator view to match
    # the pristine reference dimensions.
    image = cv2.resize(
        image,
        (480, 480),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Ignore the top portion containing
    # the benchmark step-counter overlay.
    gray[:95, :] = 0

    gray = cv2.resize(
        gray,
        (SIZE, SIZE),
        interpolation=cv2.INTER_AREA
    )

    mask = np.ones(
        (SIZE, SIZE),
        dtype=bool
    )

    mask[:24, :] = False

    return gray[mask].astype(np.int16)


# --------------------------------------------------
# LOAD PRISTINE REFERENCE FRAMES
# --------------------------------------------------

references = []

for step in range(1, STEPS + 1):

    path = (
        REFERENCE / f"frame_{step:03d}.png"
    )

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(
            f"Missing reference: {path}"
        )

    references.append(
        prepare(image)
    )

references = np.stack(references)

print(
    "Loaded pristine reference steps:",
    len(references)
)


# --------------------------------------------------
# LOAD INSIGHTS V2 FRAMES
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open {VIDEO}"
    )

cap.set(
    cv2.CAP_PROP_POS_FRAMES,
    START_FRAME
)

captured = []

for frame_number in range(
    START_FRAME,
    END_FRAME + 1
):

    success, frame = cap.read()

    if not success:
        cap.release()
        raise RuntimeError(
            f"Could not read video frame {frame_number}"
        )

    # Extract corrected simulator region.
    crop = frame[
        Y:Y + H,
        X:X + W
    ]

    if crop.shape[:2] != (H, W):
        raise RuntimeError(
            "Invalid simulator crop"
        )

    captured.append(
        prepare(crop)
    )

cap.release()

captured = np.stack(captured)

print(
    "Loaded INSIGHTS frames:",
    len(captured)
)


# --------------------------------------------------
# COMPUTE VISUAL MATCHING ERRORS
# --------------------------------------------------

cost = np.empty(
    (len(captured), STEPS),
    dtype=np.float64
)

for i, frame in enumerate(captured):

    cost[i] = np.abs(
        references - frame[None, :]
    ).mean(axis=1)


# --------------------------------------------------
# CHRONOLOGICAL FRAME ALIGNMENT
# --------------------------------------------------

n_frames = len(captured)

dp = np.full(
    (n_frames, STEPS),
    np.inf
)

previous = np.full(
    (n_frames, STEPS),
    -1,
    dtype=np.int32
)

# Start at pristine step 1.
dp[0, 0] = cost[0, 0]

for i in range(1, n_frames):

    for j in range(STEPS):

        # Allowed transitions:
        # 0 = same reference step
        # 1 = next reference step
        # 2 = skip one reference step
        for advance in (0, 1, 2):

            old_step = j - advance

            if old_step < 0:
                continue

            penalty = (
                SKIP_PENALTY
                if advance == 2
                else 0
            )

            candidate = (
                dp[i - 1, old_step]
                + penalty
            )

            if candidate < dp[i, j]:

                dp[i, j] = candidate
                previous[i, j] = old_step

        dp[i, j] += cost[i, j]


# --------------------------------------------------
# RECOVER MATCHED SIMULATION STEPS
# --------------------------------------------------

matches = np.zeros(
    n_frames,
    dtype=np.int32
)

# End at pristine step 100.
matches[-1] = STEPS - 1

for i in range(n_frames - 1, 0, -1):

    old_step = previous[
        i,
        matches[i]
    ]

    if old_step < 0:
        raise RuntimeError(
            "Alignment backtracking failed"
        )

    matches[i - 1] = old_step

matched_steps = matches + 1


# --------------------------------------------------
# VALIDATE ALIGNMENT
# --------------------------------------------------

changes = np.diff(matched_steps)

assert np.all(changes >= 0)
assert np.all(changes <= 2)

unique = set(
    matched_steps.tolist()
)

missing = sorted(
    set(range(1, STEPS + 1))
    - unique
)

frame_numbers = np.arange(
    START_FRAME,
    END_FRAME + 1
)

result = pd.DataFrame({
    "video_frame": frame_numbers,
    "matched_step": matched_steps,
    "matching_mae": cost[
        np.arange(n_frames),
        matches
    ]
})

destination = (
    OUT / "v2_candidate_alignment.csv"
)

result.to_csv(
    destination,
    index=False
)


# --------------------------------------------------
# CHECK KNOWN FRAME 485 = STEP 28
# --------------------------------------------------

anchor_rows = result.loc[
    result["video_frame"] == 485
]

anchor_step = int(
    anchor_rows["matched_step"].iloc[0]
)

print("\nINSIGHTS V2 ALIGNMENT")
print("--------------------------------")

print("Recorded frames:", n_frames)
print("Reference steps:", STEPS)
print("Unique matched steps:", len(unique))
print("Missing steps:", missing)

print(
    "Repeated-step transitions:",
    int(np.sum(changes == 0))
)

print(
    "Skipped-step transitions:",
    int(np.sum(changes == 2))
)

print(
    "Frame 485 matched step:",
    anchor_step
)

print("Known frame 485 step: 28")

print(
    "Average matching MAE:",
    round(
        result["matching_mae"].mean(),
        4
    )
)

print("Saved:", destination)

if anchor_step == 28:
    print("Known frame checkpoint: PASSED")
else:
    print("Known frame checkpoint: NEEDS REVIEW")


# --------------------------------------------------
# PRINT SELECTED STEP MATCHES
# --------------------------------------------------

print("\nSELECTED ALIGNMENTS")
print("--------------------------------")

for step in [1, 28, 53, 75, 100]:

    candidates = result.loc[
        result["matched_step"] == step
    ]

    if candidates.empty:

        print(
            f"Step {step}: NO MATCH"
        )

        continue

    best = candidates.loc[
        candidates["matching_mae"].idxmin()
    ]

    print(
        f"Step {step:3d} -> "
        f"video frame {int(best['video_frame'])}, "
        f"MAE {best['matching_mae']:.3f}"
    )
