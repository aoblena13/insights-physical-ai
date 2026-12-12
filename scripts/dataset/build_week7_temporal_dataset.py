from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results/week7")
dt = 0.04  # 25 Hz simulation

summary = pd.read_csv(root / "dataset_image_summary.csv")

for split in ["train", "validation", "test"]:

    data = np.load(root / f"{split}_features.npz")
    features = data["features"]
    xyz = data["xyz"]

    label_paths = summary.loc[
    summary["split"] == split, "label_csv"
]

    rows = pd.concat(
        [pd.read_csv(path) for path in label_paths],
        ignore_index=True
    )

    # Verify cached features correspond to the correct XYZ labels
    if len(rows) != len(xyz) or not np.allclose(
        rows[["x", "y", "z"]].to_numpy(),
        xyz,
        atol=1e-5,
        rtol=0
    ):
        raise ValueError(f"{split}: Feature-label alignment failed")

    inputs = []
    positions = []
    velocities = []
    episodes = []
    steps_out = []

    # Keep sequences inside their own episodes
    for episode, group in rows.groupby("episode", sort=False):

        indices = group.index.to_numpy()
        steps = group["step"].to_numpy()

        for j in range(3, len(indices)):

            # Require four consecutive simulation steps
            if not np.all(np.diff(steps[j-3:j+1]) == 1):
                continue

            ids = indices[j-3:j+1]
            current = indices[j]
            previous = indices[j-1]

            # Four frames: 4 × 512 = 2048 features
            inputs.append(features[ids].reshape(-1))

            # Position at time t
            positions.append(xyz[current])

            # Velocity between t-1 and t
            velocities.append(
                (xyz[current] - xyz[previous]) / dt
            )

            episodes.append(episode)
            steps_out.append(steps[j])

    output = root / f"{split}_temporal.npz"

    np.savez_compressed(
        output,
        features=np.asarray(inputs, dtype=np.float32),
        position=np.asarray(positions, dtype=np.float32),
        velocity=np.asarray(velocities, dtype=np.float32),
        episode=np.asarray(episodes),
        step=np.asarray(steps_out)
    )

    print(f"\n{split.upper()}")
    print("Sequences:", len(inputs))
    print("Input shape:", np.asarray(inputs).shape)
    print("Position shape:", np.asarray(positions).shape)
    print("Velocity shape:", np.asarray(velocities).shape)
    print("Saved:", output)