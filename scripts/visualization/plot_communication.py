import matplotlib.pyplot as plt
import numpy as np

from src.sensors.communication import SensorCommunication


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


sample_rate = 100
dt = 1.0 / sample_rate
num_samples = 100


for name, settings in configs.items():

    communication = SensorCommunication(
        latency_ms=settings["latency_ms"],
        timestamp_jitter_ms=settings["timestamp_jitter_ms"],
        drop_probability=settings["drop_probability"],
    )

    times = []
    delays = []

    for step in range(num_samples):

        measurement_time = step * dt

        if communication.should_drop():
            continue

        arrival_time = communication.get_arrival_time(
            measurement_time
        )

        times.append(measurement_time)
        delays.append(
            (arrival_time - measurement_time) * 1000
        )


    plt.figure(figsize=(8, 5))

    plt.plot(
        times,
        delays,
        marker="."
    )

    plt.xlabel("Measurement time (seconds)")
    plt.ylabel("Arrival delay (ms)")
    plt.title(f"Sensor Communication Delay - {name}")
    plt.grid()

    plt.savefig(
        f"results/communication_{name}.png"
    )

    plt.show()