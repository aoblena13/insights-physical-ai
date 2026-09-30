import matplotlib.pyplot as plt
import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std


# -------------------------
# Perfect sensor value
# -------------------------

perfect_accel = np.array([1.0, 0.0, 0.0])

noise_levels = ("clean", "low", "medium", "high")


# -------------------------
# Generate measurements
# -------------------------

measurements = {}

for level in noise_levels:

    noise_std = get_noise_std(level)

    noise = IMUNoise(
        accel_noise_std=noise_std,
        gyro_noise_std=noise_std
    )

    values = []

    for _ in range(1000):
        noisy_accel = noise.apply_accel_noise(perfect_accel)
        values.append(noisy_accel[0])

    measurements[level] = values


# -------------------------
# Plot distributions
# -------------------------

plt.figure(figsize=(8, 5))

for level in noise_levels:
    plt.hist(
        measurements[level],
        bins=40,
        alpha=0.5,
        label=level
    )

plt.axvline(
    x=1.0,
    linestyle="--",
    label="True value"
)

plt.xlabel("Measured acceleration X (m/s²)")
plt.ylabel("Count")
plt.title("Effect of Gaussian Noise on IMU Measurements")
plt.legend()
plt.grid()

plt.savefig(
    "results/noise_distribution.png"
)

plt.show()