import numpy as np
from src.evaluation.metrics import (
    position_mae,
    position_rmse,
    velocity_mae,
    velocity_rmse,
    acceleration_rmse,
    orientation_error,
    timing_error
)
ground_truth = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0]
])

reconstructed = np.array([
    [0.0, 0.0, 0.0],
    [1.04, 0.0, 0.0]
])

print("Position MAE:", position_mae(ground_truth, reconstructed))
print("Position RMSE:", position_rmse(ground_truth, reconstructed))

# Test velocity metrics
gt = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.08, 0.0, 0.0]
])

rec = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.088, 0.0, 0.0]
])

print("Velocity MAE:", velocity_mae(gt, rec))
print("Velocity RMSE:", velocity_rmse(gt, rec))

# Test acceleration RMSE
gt_acc = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.08, 0.0, 0.0]
])

rec_acc = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.088, 0.0, 0.0]
])

print(
    "Acceleration RMSE:",
    acceleration_rmse(gt_acc, rec_acc)
)

# Test orientation error
gt_orientation = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0]
])

rec_orientation = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [np.cos(np.pi/4), 0.0, 0.0, np.sin(np.pi/4)]
])

print(
    "Orientation Error:",
    orientation_error(gt_orientation, rec_orientation)
)

# Test timing error
gt_times = np.array([0.0, 1.0, 2.0])

rec_times = np.array([0.0, 1.05, 2.10])

print(
    "Timing Error:",
    timing_error(gt_times, rec_times)
)

# Test velocity with a missing simulation step
gt_gap = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.12, 0.0, 0.0]
])

rec_gap = np.array([
    [0.00, 0.0, 0.0],
    [0.04, 0.0, 0.0],
    [0.16, 0.0, 0.0]
])

steps = np.array([0, 1, 3])

print("Gap Velocity MAE:",
      velocity_mae(gt_gap, rec_gap, steps=steps))

print("Gap Velocity RMSE:",
      velocity_rmse(gt_gap, rec_gap, steps=steps))

print(
    "Gap Acceleration RMSE:",
    acceleration_rmse(gt_gap, rec_gap, steps=steps)
)