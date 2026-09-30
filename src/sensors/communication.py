import numpy as np


class SensorCommunication:
    def __init__(
        self,
        latency_ms=0.0,
        timestamp_jitter_ms=0.0,
        drop_probability=0.0
    ):
        self.latency_ms = latency_ms
        self.timestamp_jitter_ms = timestamp_jitter_ms
        self.drop_probability = drop_probability

    def should_drop(self):
        return np.random.random() < self.drop_probability

    def get_arrival_time(self, measurement_time):
        latency_seconds = self.latency_ms / 1000.0
        jitter_seconds = (
            np.random.normal(0, self.timestamp_jitter_ms)
            / 1000.0
        )

        return measurement_time + latency_seconds + jitter_seconds