import matplotlib.pyplot as plt
import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std
from src.sensors.bias import SensorBias


# -------------------------
# True sensor value
# -------------------------

true_accel = np.array([1.0, 0.0, 0.0])


# -------------------------
# Sensor models
# -------------------------

noise = IMUNoise(
    accel_noise_std=get_noise_std("medium"),
    gyro_noise_std=get_noise_std("medium")
)

bias = SensorBias(
    accel_drift_rate=0.01,
    gyro_drift_rate=0.005
)


# -------------------------
# Generate measurements
# -------------------------

dt = 0.01
num_samples = 500

times = []
measurements = []

for step in range(num_samples):

    current_time = (step + 1) * dt

    bias.update(dt)

    biased_accel = bias.apply_accel_bias(true_accel)

    measured_accel = noise.apply_accel_noise(
        biased_accel
    )

    times.append(current_time)
    measurements.append(measured_accel[0])


# -------------------------
# Plot
# -------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    times,
    measurements,
    label="Measured acceleration"
)

plt.axhline(
    y=1.0,
    linestyle="--",
    label="True acceleration"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Acceleration X (m/s²)")
plt.title("IMU Measurement with Noise and Bias Drift")
plt.legend()
plt.grid()

plt.savefig(
    "results/sensor_stack.png"
)

plt.show()