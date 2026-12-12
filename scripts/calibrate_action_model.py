
from pathlib import Path
import numpy as np

dataset = Path("results/week5/dataset")
output = Path("results/week6/action_model.npz")
output.parent.mkdir(parents=True, exist_ok=True)

X_train = []
Y_train = []

# Train using episodes OTHER than episode 002
for file in sorted(dataset.glob("episode_*.npz")):
    if file.name == "episode_002.npz":
        continue

    with np.load(file) as data:
        actions = data["actions"][:, :3]
        positions = data["observations"][:, :3]

    # True displacement per simulation step
    movement = np.diff(positions, axis=0)

    # Include previous action to account for delayed response
    previous = np.vstack([
        np.zeros((1, 3)),
        actions[:-1]
    ])

    features = np.column_stack([
        actions,
        previous,
        np.ones(len(actions))
    ])

    X_train.append(features)
    Y_train.append(movement)

X_train = np.vstack(X_train)
Y_train = np.vstack(Y_train)

# Learn mapping from commands to displacement
coefficients, _, _, _ = np.linalg.lstsq(
    X_train, Y_train, rcond=None
)

np.savez_compressed(
    output,
    coefficients=coefficients
)

# Evaluate on episode 002 (not used in training)
with np.load(dataset / "episode_002.npz") as data:
    test_actions = data["actions"][:, :3]
    test_positions = data["observations"][:, :3]

previous = np.vstack([
    np.zeros((1, 3)),
    test_actions[:-1]
])

X_test = np.column_stack([
    test_actions,
    previous,
    np.ones(len(test_actions))
])

predicted_movement = X_test @ coefficients
actual_movement = np.diff(test_positions, axis=0)

# Reconstruct full trajectory by accumulating movements
estimated_positions = np.vstack([
    test_positions[0],
    test_positions[0] + np.cumsum(predicted_movement, axis=0)
])

position_errors = np.linalg.norm(
    estimated_positions - test_positions,
    axis=1
)

movement_errors = np.linalg.norm(
    predicted_movement - actual_movement,
    axis=1
)

print("\nWEEK 6 - ACTION MODEL CALIBRATION")
print("--------------------------------")
print("Training samples:", len(X_train))
print("Test episode: 002")
print("Test actions:", len(test_actions))

print("\nRESULTS")
print("--------------------------------")
print(
    f"Mean per-step movement error: "
    f"{movement_errors.mean():.4f} m"
)
print(
    f"Mean accumulated position error: "
    f"{position_errors.mean():.4f} m"
)
print(
    f"Maximum accumulated position error: "
    f"{position_errors.max():.4f} m"
)
print("Saved:", output)
