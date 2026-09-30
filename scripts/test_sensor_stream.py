import numpy as np

from src.sensors.communication import SensorCommunication


# -------------------------
# Communication settings
# -------------------------

configs = {
    "normal": {
        "latency_ms": 5,
        "timestamp_jitter_ms": 1,
        "drop_probability": 0.01,
    },
    "bad": {
        "latency_ms": 50,
        "timestamp_jitter_ms": 15,
        "drop_probability": 0.10,
    },
}


# -------------------------
# Sensor stream settings
# -------------------------

sample_rate = 100
dt = 1.0 / sample_rate
duration = 1.0

num_samples = int(sample_rate * duration)


# -------------------------
# Test each configuration
# -------------------------

for name, settings in configs.items():

    communication = SensorCommunication(
        latency_ms=settings["latency_ms"],
        timestamp_jitter_ms=settings["timestamp_jitter_ms"],
        drop_probability=settings["drop_probability"],
    )

    received = 0
    dropped = 0
    delays = []

    for step in range(num_samples):

        measurement_time = step * dt

        if communication.should_drop():
            dropped += 1
            continue

        arrival_time = communication.get_arrival_time(
            measurement_time
        )

        received += 1

        # Calculate the delay for THIS measurement
        delay = arrival_time - measurement_time
        delays.append(delay)

    print()
    print("Configuration:", name)
    print("Measurements:", num_samples)
    print("Received:", received)
    print("Dropped:", dropped)

    if delays:
        print(
            "Average arrival delay:",
            round(np.mean(delays) * 1000, 2),
            "ms"
        )