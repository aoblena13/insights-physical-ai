
"""Record 100 Hz virtual IMU data for Week 8 benchmark."""

from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pandas as pd

from src.sensors.imu import VirtualIMU


gym.register_envs(gymnasium_robotics)

ROOT = Path("results/week8/insights_vs_pristine")
ROOT.mkdir(parents=True, exist_ok=True)

actions = np.load("results/benchmark_actions.npy")

truth = pd.read_csv(
    ROOT / "benchmark_ground_truth.csv"
).sort_values("step")

assert len(actions) == 100
assert len(truth) == 100

np.testing.assert_array_equal(
    truth["step"].to_numpy(),
    np.arange(1, 101)
)

expected_xyz = truth[["x", "y", "z"]].to_numpy()

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

try:
    obs, _ = env.reset(seed=42)

    sim = env.unwrapped

    assert sim.n_substeps == 20
    assert np.isclose(
        sim.model.opt.timestep, 0.002
    )

    site = mujoco.mj_name2id(
        sim.model,
        mujoco.mjtObj.mjOBJ_SITE,
        "robot0:grip"
    )

    assert site >= 0

    t0 = float(sim.data.time)
    imu = VirtualIMU(dt=0.01)

    records = []
    max_position_error = 0.0

    def measure():

        velocity = np.zeros(6, dtype=np.float64)

        mujoco.mj_objectVelocity(
            sim.model,
            sim.data,
            mujoco.mjtObj.mjOBJ_SITE,
            site,
            velocity,
            0
        )

        timestamp = round(
            float(sim.data.time) - t0,
            8
        )

        reading = imu.measure(
            timestamp,
            velocity[3:],
            velocity[:3]
        )

        records.append(reading)

    # Record every 5 physics substeps = 100 Hz.
    def recorded_step(action):

        for substep in range(sim.n_substeps):

            mujoco.mj_step(
                sim.model,
                sim.data
            )

            if (substep + 1) % 5 == 0:
                measure()

    # Include initial sensor measurement.
    measure()

    # Match existing Week 8 sensor recorder.
    sim._mujoco_step = recorded_step

    for step, action in enumerate(
        actions, start=1
    ):

        obs, _, _, _, _ = env.step(action)

        env.render()
        actual_xyz = obs["observation"][:3]
        expected = expected_xyz[step - 1]

        error = np.linalg.norm(
            actual_xyz - expected
        )

        max_position_error = max(
            max_position_error,
            float(error)
        )

        if error > 1e-6:
            raise RuntimeError(
                f"Replay mismatch at step {step}: "
                f"{error:.8f} m"
            )

    data = pd.DataFrame(records)

    expected_samples = 4 * len(actions) + 1

    assert len(data) == expected_samples

    np.testing.assert_allclose(
        data["timestamp"].to_numpy(),
        np.arange(expected_samples) / 100,
        atol=1e-7,
        rtol=0
    )

    if not np.isfinite(
        data.to_numpy(dtype=float)
    ).all():
        raise RuntimeError("Invalid IMU measurements")

    output = ROOT / "benchmark_imu_100hz.csv"

    data.to_csv(output, index=False)

    print("\nWEEK 8 BENCHMARK IMU")
    print("--------------------------------")
    print("Control steps:", len(actions))
    print("IMU samples:", len(data))
    print("IMU rate: 100 Hz")
    print("Duration: 4.00 seconds")
    print(
        "Max replay position error:",
        f"{max_position_error:.8f} m"
    )
    print("Ground-truth alignment: PASSED")
    print("Saved:", output)

finally:
    env.close()
