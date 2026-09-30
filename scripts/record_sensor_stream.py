import csv
import os
import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std
from src.sensors.bias import SensorBias
from src.sensors.quantization import Quantizer
from src.sensors.communication import SensorCommunication


# -------------------------
# Sensor setup
# -------------------------

true_accel = np.array([1.0, 0.0, 0.0])

noise = IMUNoise(
    accel_noise_std=get_noise_std("medium"),
    gyro_noise_std=get_noise_std("medium")
)

bias = SensorBias(
    accel_bias=[0.01, 0.0, 0.0],
    accel_drift_rate=0.001
)

quantizer = Quantizer(step=0.01)

communication = SensorCommunication(
    latency_ms=5,
    timestamp_jitter_ms=1,
    drop_probability=0.01
)


# -------------------------
# Stream settings
# -------------------------

sample_rate = 100
dt = 1.0 / sample_rate
duration = 2.0

num_samples = int(sample_rate * duration)


# -------------------------
# Output
# -------------------------

os.makedirs("results", exist_ok=True)

output_file = "results/sensor_stream.csv"


with open(output_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "measurement_time",
        "arrival_time",
        "accel_x",
        "accel_y",
        "accel_z"
    ])


    # -------------------------
    # Generate stream
    # -------------------------

    for step in range(num_samples):

        measurement_time = step * dt

        bias.update(dt)

        biased_accel = bias.apply_accel_bias(
            true_accel
        )

        noisy_accel = noise.apply_accel_noise(
            biased_accel
        )

        measured_accel = quantizer.quantize(
            noisy_accel
        )

        if communication.should_drop():
            continue

        arrival_time = communication.get_arrival_time(
            measurement_time
        )

        writer.writerow([
            round(measurement_time, 6),
            round(arrival_time, 6),
            measured_accel[0],
            measured_accel[1],
            measured_accel[2]
        ])


print("Saved sensor stream to:", output_file)