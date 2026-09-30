import numpy as np

from src.sensors.bias import SensorBias


# -------------------------
# Stationary sensor
# -------------------------

true_acceleration = np.array([0.0, 0.0, 0.0])

bias = SensorBias(
    accel_bias=[0.01, 0.0, 0.0]
)


# -------------------------
# Integrate acceleration
# -------------------------

velocity = np.array([0.0, 0.0, 0.0])

dt = 0.1

for step in range(100):

    measured_acceleration = bias.apply_accel_bias(
        true_acceleration
    )

    velocity += measured_acceleration * dt

    current_time = (step + 1) * dt

    if (step + 1) % 10 == 0:
        print(
            "Time:",
            round(current_time, 1),
            "Velocity:",
            velocity
        )