
from pathlib import Path
import numpy as np

folder = Path("results/week5/dataset")
files = sorted(folder.glob("episode_*.npz"))

print("\nWEEK 5 DATASET VALIDATION")
print("--------------------------------")

valid = 0
invalid = 0

for file in files:
    with np.load(file) as data:
        actions = data["actions"]
        observations = data["observations"]
        achieved = data["achieved_goals"]
        desired = data["desired_goals"]
        success = bool(data["success"])

        n = len(actions)

        checks = [
            actions.shape == (n, 4),
            observations.shape[0] == n + 1,
            achieved.shape == (n + 1, 3),
            desired.shape == (n + 1, 3),
            np.isfinite(actions).all(),
            np.isfinite(observations).all(),
            np.isfinite(achieved).all(),
            np.isfinite(desired).all(),
            success,
        ]

        if all(checks):
            valid += 1
        else:
            invalid += 1
            print("INVALID:", file.name)

print("Files found:", len(files))
print("Valid episodes:", valid)
print("Invalid episodes:", invalid)

if len(files) == 100 and invalid == 0:
    print("Result: PASS")
else:
    print("Result: FAIL")
