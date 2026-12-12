
"""Generate all five required Week 8 experiment plots."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("results/week8")
OUT = ROOT / "deliverable"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "figure.dpi": 120,
    "savefig.dpi": 200
})


def generate_plot(
    data,
    x_column,
    metrics,
    title,
    xlabel,
    filename,
    reference=None,
    reference_label=None
):
    """Generate three error panels in one PNG."""

    data = data.sort_values(x_column)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(9, 10),
        sharex=True
    )

    for ax, (column, ylabel) in zip(
        axes, metrics
    ):

        ax.plot(
            data[x_column],
            data[column],
            marker="o",
            linewidth=2,
            markersize=6,
            label="Experiment"
        )

        if reference is not None:

            ax.axhline(
                reference[column],
                linestyle="--",
                linewidth=1.5,
                label=reference_label
            )

            ax.legend()

        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

        # Leave room for markers near the edges.
        ax.margins(x=0.05, y=0.12)

    axes[-1].set_xlabel(xlabel)

    axes[-1].set_xticks(
        data[x_column].to_numpy()
    )

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.01,
        "Mean 3D Euclidean error; lower is better",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.035, 1, 0.96])

    destination = OUT / filename

    fig.savefig(
        destination,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", destination)


# ==================================================
# PLOT 1 — ERROR VS FPS
# ==================================================

fps = pd.read_csv(
    ROOT / "fps_results.csv"
)

generate_plot(
    data=fps,
    x_column="fps",
    metrics=[
        ("position_error_cm", "Position error (cm)"),
        ("velocity_error_mps", "Velocity error (m/s)"),
        ("acceleration_error_mps2", "Acceleration error (m/s²)")
    ],
    title="Week 8 — Error vs Frame Rate",
    xlabel="Frame rate (FPS)",
    filename="01_error_vs_fps.png"
)


# ==================================================
# PLOT 2 — ERROR VS RESOLUTION
# ==================================================

resolution = pd.read_csv(
    ROOT / "resolution/resolution_results.csv"
)

generate_plot(
    data=resolution,
    x_column="resolution",
    metrics=[
        ("position_error_cm", "Position error (cm)"),
        ("velocity_error_mps", "Velocity error (m/s)"),
        ("acceleration_error_mps2", "Acceleration error (m/s²)")
    ],
    title="Week 8 — Error vs Image Resolution",
    xlabel="Image width and height (pixels)",
    filename="02_error_vs_resolution.png"
)


# ==================================================
# PLOT 3 — ERROR VS COMPRESSION
# ==================================================

compression = pd.read_csv(
    ROOT / "compression/compression_results.csv"
)

# Original PNG is a lossless reference, not CRF 0.
png_rows = compression[
    compression["condition"]
    .astype(str)
    .str.contains("Original PNG", case=False)
]

assert len(png_rows) == 1

png_reference = png_rows.iloc[0]

# Plot only encoded videos along the CRF axis.
compressed = compression[
    compression["crf"].notna()
].copy()

compressed["crf"] = (
    compressed["crf"].astype(int)
)

generate_plot(
    data=compressed,
    x_column="crf",
    metrics=[
        ("position_error_cm", "Position error (cm)"),
        ("velocity_error_mps", "Velocity error (m/s)"),
        ("acceleration_error_mps2", "Acceleration error (m/s²)")
    ],
    title="Week 8 — Error vs Video Compression",
    xlabel="Compression CRF (higher = more compression)",
    filename="03_error_vs_compression.png",
    reference=png_reference,
    reference_label="Original lossless PNG"
)


# ==================================================
# PLOT 4 — ERROR VS SENSOR RATE
# ==================================================

sensor = pd.read_csv(
    ROOT / "sensor_sampling/sensor_sampling_results.csv"
)

# Separate the video-only baseline from IMU results.
video_baseline = sensor[
    sensor["model"] == "video_only"
]

imu = sensor[
    sensor["model"] == "video_imu"
].copy()

assert len(video_baseline) == 1
assert len(imu) > 0

generate_plot(
    data=imu,
    x_column="sensor_hz",
    metrics=[
        ("position_cm", "Position error (cm)"),
        ("velocity_mps", "Velocity error (m/s)"),
        ("acceleration_mps2", "Acceleration error (m/s²)")
    ],
    title="Week 8 — Error vs IMU Sampling Rate",
    xlabel="IMU sampling rate (Hz)",
    filename="04_error_vs_sensor_rate.png",
    reference=video_baseline.iloc[0],
    reference_label="Video-only baseline (no IMU)"
)


# ==================================================
# PLOT 5 — ERROR VS LATENCY
# ==================================================

latency = pd.read_csv(
    ROOT / "latency/latency_results.csv"
)

generate_plot(
    data=latency,
    x_column="delay_ms",
    metrics=[
        ("position_cm", "Position error (cm)"),
        ("velocity_mps", "Velocity error (m/s)"),
        ("acceleration_mps2", "Acceleration error (m/s²)")
    ],
    title="Week 8 — Error vs Sensor Latency",
    xlabel="Added IMU latency (milliseconds)",
    filename="05_error_vs_latency.png"
)


# ==================================================
# FINAL CHECK
# ==================================================

expected_files = [
    "01_error_vs_fps.png",
    "02_error_vs_resolution.png",
    "03_error_vs_compression.png",
    "04_error_vs_sensor_rate.png",
    "05_error_vs_latency.png"
]

for filename in expected_files:

    path = OUT / filename

    assert path.exists()
    assert path.stat().st_size > 0

print("\nWEEK 8 PLOT GENERATION COMPLETE")
print("--------------------------------")
print("Plots generated:", len(expected_files))
print("All PNG files verified: PASSED")
print("Output folder:", OUT)
