import numpy as np


class SensorBias:
    def __init__(
        self,
        accel_bias=None,
        gyro_bias=None,
        accel_drift_rate=0.0,
        gyro_drift_rate=0.0
    ):
        if accel_bias is None:
            accel_bias = np.zeros(3)

        if gyro_bias is None:
            gyro_bias = np.zeros(3)

        self.accel_bias = np.array(accel_bias, dtype=float)
        self.gyro_bias = np.array(gyro_bias, dtype=float)

        self.accel_drift_rate = accel_drift_rate
        self.gyro_drift_rate = gyro_drift_rate

    def update(self, dt):
        self.accel_bias += self.accel_drift_rate * dt
        self.gyro_bias += self.gyro_drift_rate * dt

    def apply_accel_bias(self, acceleration):
        return acceleration + self.accel_bias

    def apply_gyro_bias(self, angular_velocity):
        return angular_velocity + self.gyro_bias