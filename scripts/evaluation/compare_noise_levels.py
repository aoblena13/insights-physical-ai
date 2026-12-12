import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std


# -------------------------
# Perfect sensor values
# -------------------------

perfect_accel = np.array([1.0, 0.0, 0.0])
perfect_gyro = np.array([0.0, 0.0, 0.0])

noise_levels = ("clean", "low", "medium", "high")


# -------------------------
# Store measurements
# -------------------------

measurements = {
    level: []
    for level in noise_levels
}


# -------------------------
# Generate 100 measurements
# -------------------------

for level in noise_levels:

    noise_std = get_noise_std(level)

    noise = IMUNoise(
        accel_noise_std=noise_std,
        gyro_noise_std=noise_std
    )

    for _ in range(100):

        noisy_accel = noise.apply_accel_noise(perfect_accel)

        measurements[level].append(
            noisy_accel[0]
        )


# -------------------------
# Check results
# -------------------------

for level in noise_levels:

    values = np.array(measurements[level])

    print()
    print("Noise level:", level)
    print("Mean:", values.mean())
    print("Standard deviation:", values.std())