import numpy as np

from src.sensors.bias import SensorBias


# -------------------------
# Set up bias model
# -------------------------

bias = SensorBias(
    accel_drift_rate=0.01,
    gyro_drift_rate=0.005
)


# -------------------------
# True sensor values
# -------------------------

true_accel = np.array([1.0, 0.0, 0.0])
true_gyro = np.array([0.0, 0.0, 0.0])


# -------------------------
# Simulate 1 second
# -------------------------

dt = 0.1

for step in range(10):

    bias.update(dt)

    measured_accel = bias.apply_accel_bias(true_accel)
    measured_gyro = bias.apply_gyro_bias(true_gyro)

    print(
        "Time:",
        round((step + 1) * dt, 1),
        "Accel:",
        measured_accel,
        "Gyro:",
        measured_gyro
    )