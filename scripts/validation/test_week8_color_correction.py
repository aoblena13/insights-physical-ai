
import cv2
import numpy as np
import pandas as pd

mapping = pd.read_csv(
    "results/week8/insights_vs_pristine/v2_candidate_alignment.csv"
)

selected = (
    mapping.sort_values("matching_mae")
    .drop_duplicates("matched_step")
    .sort_values("matched_step")
)

assert selected["matched_step"].tolist() == list(range(1, 101))

video = cv2.VideoCapture(
    "results/insights_benchmark_v2.mp4"
)

if not video.isOpened():
    raise RuntimeError("Could not open INSIGHTS video")

shift = np.array([0, 13, 7], dtype=np.float32)

mask = np.ones((480, 480), dtype=bool)
mask[:90, :285] = False

before_errors = []
after_errors = []

try:
    for row in selected.itertuples():

        step = int(row.matched_step)
        frame_number = int(row.video_frame)

        pristine = cv2.imread(
            f"results/reference_frames/frame_{step:03d}.png"
        )

        if pristine is None:
            raise RuntimeError(f"Missing reference step {step}")

        video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = video.read()

        if not ok:
            raise RuntimeError(f"Missing video frame {frame_number}")

        insights = cv2.resize(
            frame[20:678, 0:1152],
            (480, 480),
            interpolation=cv2.INTER_AREA
        ).astype(np.float32)

        original = pristine.astype(np.float32)

        corrected = np.clip(insights - shift, 0, 255)

        before_errors.append(
            np.abs(original - insights)[mask].mean()
        )

        after_errors.append(
            np.abs(original - corrected)[mask].mean()
        )

finally:
    video.release()

before = float(np.mean(before_errors))
after = float(np.mean(after_errors))

print("\n100-FRAME COLOR CORRECTION TEST")
print("--------------------------------")
print("Frames tested:", len(before_errors))
print("Before MAE:", round(before, 4))
print("After MAE:", round(after, 4))
print("Error reduction:", round(
    100 * (before - after) / before, 2
), "%")
