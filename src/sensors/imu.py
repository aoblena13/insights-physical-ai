import numpy as np


class VirtualIMU:
    def __init__(self, dt):
        self.dt = dt
        self.previous_velocity = None
    
    def measure(self, timestamp, velocity, angular_velocity):
        velocity = np.array(velocity)
        angular_velocity = np.array(angular_velocity)

        if self.previous_velocity is None:
            acceleration = np.zeros(3)
        else:
            acceleration = (velocity - self.previous_velocity) / self.dt

        self.previous_velocity = velocity

        return {
            "timestamp": timestamp,
            "ax": acceleration[0],
            "ay": acceleration[1],
            "az": acceleration[2],
            "gx": angular_velocity[0],
            "gy": angular_velocity[1],
            "gz": angular_velocity[2],
        }