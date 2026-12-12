import numpy as np


def position_mae(ground_truth, reconstructed):
    errors = np.linalg.norm(
        ground_truth - reconstructed, axis=1
    )
    return np.mean(errors)

def position_rmse(ground_truth, reconstructed):
    errors = np.linalg.norm(
        ground_truth - reconstructed, axis=1
    )
    return np.sqrt(np.mean(errors ** 2))

def velocity_mae(ground_truth, reconstructed, dt=0.04, steps=None):

    if steps is None:
        time_intervals = np.full(len(ground_truth) - 1, dt)
    else:
        time_intervals = np.diff(steps) * dt

    gt_velocity = np.diff(ground_truth, axis=0) / time_intervals[:, None]
    rec_velocity = np.diff(reconstructed, axis=0) / time_intervals[:, None]

    errors = np.linalg.norm(
        gt_velocity - rec_velocity, axis=1
    )

    return np.mean(errors)


def velocity_rmse(ground_truth, reconstructed, dt=0.04, steps=None):

    if steps is None:
        time_intervals = np.full(len(ground_truth) - 1, dt)
    else:
        time_intervals = np.diff(steps) * dt

    gt_velocity = np.diff(ground_truth, axis=0) / time_intervals[:, None]
    rec_velocity = np.diff(reconstructed, axis=0) / time_intervals[:, None]

    errors = np.linalg.norm(
        gt_velocity - rec_velocity, axis=1
    )

    return np.sqrt(np.mean(errors ** 2))


def acceleration_rmse(ground_truth, reconstructed, dt=0.04, steps=None):

    if steps is None:
        time_intervals = np.full(len(ground_truth) - 1, dt)
    else:
        time_intervals = np.diff(steps) * dt

    # Calculate velocity
    gt_velocity = np.diff(ground_truth, axis=0) / time_intervals[:, None]
    rec_velocity = np.diff(reconstructed, axis=0) / time_intervals[:, None]

    # Time between the midpoints of velocity intervals
    acceleration_intervals = (
        time_intervals[:-1] + time_intervals[1:]
    ) / 2

    # Calculate acceleration
    gt_acceleration = np.diff(gt_velocity, axis=0) / acceleration_intervals[:, None]
    rec_acceleration = np.diff(rec_velocity, axis=0) / acceleration_intervals[:, None]

    errors = np.linalg.norm(
        gt_acceleration - rec_acceleration, axis=1
    )

    return np.sqrt(np.mean(errors ** 2))

def orientation_error(ground_truth, reconstructed):
    # Normalize quaternions
    gt = ground_truth / np.linalg.norm(
        ground_truth, axis=1, keepdims=True
    )
    rec = reconstructed / np.linalg.norm(
        reconstructed, axis=1, keepdims=True
    )

    # Compare orientations
    dot = np.sum(gt * rec, axis=1)
    dot = np.clip(np.abs(dot), 0, 1)

    # Calculate angular difference
    angles = 2 * np.arccos(dot)

    # Convert radians to degrees
    return np.mean(np.degrees(angles))

def timing_error(ground_truth_times, reconstructed_times):
    errors = np.abs(
        ground_truth_times - reconstructed_times
    )

    return np.mean(errors) * 1000