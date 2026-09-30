import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std
from src.sensors.bias import SensorBias


# -------------------------
# True sensor values
# -------------------------

true_accel = np.array([1.0, 0.0, 0.0])
true_gyro = np.array([0.0, 0.0, 0.0])


# -------------------------
# Set up noise
# -------------------------

noise = IMUNoise(
    accel_noise_std=get_noise_std("medium"),
    gyro_noise_std=get_noise_std("medium")
)


# -------------------------
# Set up bias and drift
# -------------------------

bias = SensorBias(
    accel_drift_rate=0.01,
    gyro_drift_rate=0.005
)


# -------------------------
# Simulate measurements
# -------------------------

dt = 0.1

for step in range(10):

    # Update slowly changing bias
    bias.update(dt)

    # Apply bias/drift first
    biased_accel = bias.apply_accel_bias(true_accel)
    biased_gyro = bias.apply_gyro_bias(true_gyro)

    # Then apply random noise
    measured_accel = noise.apply_accel_noise(biased_accel)
    measured_gyro = noise.apply_gyro_noise(biased_gyro)

    print()
    print("Time:", round((step + 1) * dt, 1))
    print("Acceleration:", measured_accel)
    print("Gyro:", measured_gyro)