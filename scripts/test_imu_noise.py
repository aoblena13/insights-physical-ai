import numpy as np

from src.sensors.imu import VirtualIMU
from src.sensors.noise import IMUNoise, get_noise_std


# -------------------------
# Set up virtual IMU
# -------------------------

imu = VirtualIMU(dt=0.04)


# -------------------------
# Create test motion
# -------------------------

velocity_1 = np.array([0.20, 0.0, 0.0])
velocity_2 = np.array([0.24, 0.0, 0.0])

angular_velocity = np.array([0.0, 0.0, 0.0])


# First measurement establishes velocity history
imu.measure(
    0.04,
    velocity_1,
    angular_velocity
)


# Second measurement produces acceleration
perfect = imu.measure(
    0.08,
    velocity_2,
    angular_velocity
)


# -------------------------
# Extract perfect IMU values
# -------------------------

perfect_accel = np.array([
    perfect["ax"],
    perfect["ay"],
    perfect["az"]
])

perfect_gyro = np.array([
    perfect["gx"],
    perfect["gy"],
    perfect["gz"]
])


# -------------------------
# Compare noise levels
# -------------------------

noise_levels = ("clean", "low", "medium", "high")

for level in noise_levels:

    noise_std = get_noise_std(level)

    noise = IMUNoise(
        accel_noise_std=noise_std,
        gyro_noise_std=noise_std
    )

    noisy_accel = noise.apply_accel_noise(perfect_accel)
    noisy_gyro = noise.apply_gyro_noise(perfect_gyro)

    print()
    print("Noise level:", level)
    print("Acceleration:", noisy_accel)
    print("Gyro:", noisy_gyro)