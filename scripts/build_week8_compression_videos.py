from pathlib import Path
import subprocess
import numpy as np

week7 = Path("results/week7")
output = Path("results/week8/compression")
output.mkdir(parents=True, exist_ok=True)

data = np.load("results/week8/test_25fps.npz")

episodes = np.unique(data["episode"])
crf_values = [18, 24, 30, 36, 42]

print("Test episodes:", len(episodes))

for crf in crf_values:

    total_bytes = 0

    for episode in episodes:

        folder = week7 / "images" / "test" / str(episode)

        images = sorted(folder.glob("step_*.png"))
        steps = [int(p.stem.split("_")[1]) for p in images]

        # Verify all original frames exist consecutively
        assert steps == list(range(len(steps))), (
            f"Missing or unordered frames: {episode}"
        )

        video = output / f"{episode}_crf{crf}.mp4"

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-framerate", "25",
            "-start_number", "0",
            "-i", str(folder / "step_%03d.png"),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            str(video)
        ]

        subprocess.run(command, check=True)

        # Verify encoded frame count
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-count_frames",
                "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video)
            ],
            capture_output=True,
            text=True,
            check=True
        )

        assert int(probe.stdout.strip()) == len(images), (
            f"Frame count mismatch: {video}"
        )

        total_bytes += video.stat().st_size

    print(
        f"CRF {crf} | "
        f"{len(episodes)} videos | "
        f"Total size: {total_bytes / 1024**2:.2f} MB | "
        "Frame counts: PASSED"
    )

print("\nCompression videos created successfully.")