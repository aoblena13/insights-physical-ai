
from pathlib import Path
import numpy as np

root = Path("results/week8/camera_angle")
source = root / "features"
output = root / "temporal"
output.mkdir(parents=True, exist_ok=True)

views = ["original", "front", "45_degree", "side", "overhead"]
splits = ["train", "validation", "test"]

dt = 0.04  # 25 Hz simulation

for split in splits:
    reference = None

    for view in views:
        data = np.load(source / f"{view}_{split}.npz")

        features = data["features"]
        xyz = data["xyz"]
        episodes = data["episode"]
        steps = data["step"]

        assert features.shape == (len(xyz), 512)
        assert xyz.shape == (len(features), 3)

        # All cameras must have identical states and labels.
        if reference is None:
            reference = {
                "xyz": xyz.copy(),
                "episode": episodes.copy(),
                "step": steps.copy()
            }
        else:
            for key in ["xyz", "episode", "step"]:
                np.testing.assert_array_equal(
                    data[key], reference[key]
                )

        inputs = []
        positions = []
        velocities = []
        episode_ids = []
        target_steps = []

        for episode in dict.fromkeys(episodes):
            ids = np.where(episodes == episode)[0]
            ids = ids[np.argsort(steps[ids])]

            ep_steps = steps[ids]

            # Verify each episode has consecutive steps.
            assert np.array_equal(
                ep_steps,
                np.arange(len(ids))
            )

            for j in range(3, len(ids)):
                current = ids[j]
                previous = ids[j - 1]

                inputs.append(
                    features[ids[j-3:j+1]].reshape(2048)
                )

                positions.append(xyz[current])

                velocities.append(
                    (xyz[current] - xyz[previous]) / dt
                )

                episode_ids.append(episode)
                target_steps.append(steps[current])

        result = {
            "features": np.asarray(inputs, dtype=np.float32),
            "position": np.asarray(positions, dtype=np.float32),
            "velocity": np.asarray(velocities, dtype=np.float32),
            "episode": np.asarray(episode_ids),
            "step": np.asarray(target_steps, dtype=np.int32)
        }

        filename = output / f"{view}_{split}.npz"
        np.savez_compressed(filename, **result)

        print(
            f"{view:10s} | {split:10s} | "
            f"{len(inputs)} sequences | "
            f"{result['features'].shape}",
            flush=True
        )

print("\nCamera temporal datasets created successfully.")
print("Cross-camera ground-truth alignment: PASSED")
