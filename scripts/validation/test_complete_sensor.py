import numpy as np

from src.sensors.noise import IMUNoise, get_noise_std
from src.sensors.bias import SensorBias
from src.sensors.quantization import Quantizer
from src.sensors.communication import SensorCommunication


# -------------------------
# True sensor value
# -------------------------

true_accel = np.array([1.0, 0.0, 0.0])


# -------------------------
# Sensor imperfections
# -------------------------

noise = IMUNoise(
    accel_noise_std=get_noise_std("medium"),
    gyro_noise_std=get_noise_std("medium")
)

bias = SensorBias(
    accel_bias=[0.01, 0.0, 0.0],
    accel_drift_rate=0.001
)

quantizer = Quantizer(
    step=0.01
)


# -------------------------
# Communication
# -------------------------

communication = SensorCommunication(
    latency_ms=5,
    timestamp_jitter_ms=1,
    drop_probability=0.01
)


# -------------------------
# Generate sensor stream
# -------------------------

sample_rate = 100
dt = 1.0 / sample_rate

for step in range(20):

    measurement_time = step * dt

    # Update bias drift
    bias.update(dt)

    # Apply sensor effects
    biased_accel = bias.apply_accel_bias(
        true_accel
    )

    noisy_accel = noise.apply_accel_noise(
        biased_accel
    )

    measured_accel = quantizer.quantize(
        noisy_accel
    )

    # Simulate communication
    if communication.should_drop():
        print(
            "DROPPED measurement at",
            round(measurement_time, 3),
            "s"
        )
        continue

    arrival_time = communication.get_arrival_time(
        measurement_time
    )

    print(
        "Measurement:",
        round(measurement_time, 3),
        "s | Arrival:",
        round(arrival_time, 4),
        "s | Accel:",
        measured_accel
    )