from pathlib import Path
import numpy as np
import json

# Find our 100 saved episodes
episodes = sorted(
    Path("results/week5/dataset").glob("episode_*.npz")
)

assert len(episodes) == 100

# Shuffle reproducibly
rng = np.random.default_rng(42)
rng.shuffle(episodes)

# Split entire episodes
splits = {
    "train": episodes[:70],
    "validation": episodes[70:85],
    "test": episodes[85:]
}

# Save split assignments
output = Path("results/week7")
output.mkdir(parents=True, exist_ok=True)

with open(output / "dataset_splits.json", "w") as f:
    json.dump(
        {name: [p.stem for p in paths]
         for name, paths in splits.items()},
        f,
        indent=2
    )

for name, paths in splits.items():
    print(f"{name}: {len(paths)} episodes")