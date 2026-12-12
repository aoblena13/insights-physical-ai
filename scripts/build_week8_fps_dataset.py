from pathlib import Path
import numpy as np

root = Path("results/week7")
output = Path("results/week8")
output.mkdir(parents=True, exist_ok=True)

data = np.load(root / "test_temporal.npz")

episodes = data["episode"]
steps = data["step"]
features = data["features"].reshape(-1, 4, 512)

results = {}

for fps in [25, 20, 15, 10, 5]:

    inputs = []
    positions = []
    velocities = []
    episode_ids = []
    target_steps = []
    source_steps = []

    for episode in np.unique(episodes):

        indices = np.where(episodes == episode)[0]
        indices = indices[np.argsort(steps[indices])]

        episode_steps = steps[indices]

        assert episode_steps[0] == 3
        assert np.all(np.diff(episode_steps) == 1)

        # Recover each frame's cached visual features.
        frame_map = {
            j: features[indices[0], j]
            for j in range(4)
        }

        row_map = {}

        for i in indices:
            t = int(steps[i])
            frame_map[t] = features[i, -1]
            row_map[t] = i

        last_step = max(frame_map)

        # Select existing 25 Hz frames nearest to the
        # requested frame-rate sampling schedule.
        times = np.arange(
            0,
            int(np.ceil(last_step * fps / 25)) + 2
        )

        schedule = np.rint(times * 25 / fps).astype(int)
        schedule = np.unique(
            schedule[
                (schedule >= 0) &
                (schedule <= last_step)
            ]
        )

        for j in range(3, len(schedule)):

            t = int(schedule[j])

            # Same evaluation moments for every FPS.
            if t < 15 or t % 5 != 0:
                continue

            selected = schedule[j-3:j+1]

            x = np.concatenate([
                frame_map[int(s)] for s in selected
            ])

            i = row_map[t]

            inputs.append(x)
            positions.append(data["position"][i])
            velocities.append(data["velocity"][i])
            episode_ids.append(episode)
            target_steps.append(t)
            source_steps.append(selected)

    filename = output / f"test_{fps}fps.npz"

    np.savez_compressed(
        filename,
        features=np.asarray(inputs, dtype=np.float32),
        position=np.asarray(positions, dtype=np.float32),
        velocity=np.asarray(velocities, dtype=np.float32),
        episode=np.asarray(episode_ids),
        step=np.asarray(target_steps),
        source_steps=np.asarray(source_steps, dtype=np.int32)
    )

    results[fps] = list(zip(episode_ids, target_steps))

    print(
        f"{fps} FPS | "
        f"{len(inputs)} sequences | "
        f"Input shape: {np.asarray(inputs).shape}"
    )

# Confirm that all FPS datasets use identical test moments.
for fps in [20, 15, 10, 5]:
    assert results[fps] == results[25], (
        f"Evaluation steps differ at {fps} FPS"
    )

print("\nCommon evaluation steps: PASSED")
print("Saved datasets in:", output)