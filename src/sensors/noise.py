import numpy as np


NOISE_LEVELS = {
    "clean": 0.0,
    "low": 0.01,
    "medium": 0.05,
    "high": 0.1,
}

def get_noise_std(noise_level):
    if noise_level not in NOISE_LEVELS:
        raise ValueError("Unsupported noise level")

    return NOISE_LEVELS[noise_level]

def add_gaussian_noise(value, noise_std):
    noise = np.random.normal(0.0, noise_std)

    return value + noise


class IMUNoise:
    def __init__(self, accel_noise_std, gyro_noise_std):
        self.accel_noise_std = accel_noise_std
        self.gyro_noise_std = gyro_noise_std

    def apply_accel_noise(self, acceleration):
        noise = np.random.normal(
            0.0,
            self.accel_noise_std,
            size=3
        )

        return acceleration + noise

    def apply_gyro_noise(self, angular_velocity):
        noise = np.random.normal(
            0.0,
            self.gyro_noise_std,
            size=3
        )

        return angular_velocity + noise