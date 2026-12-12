
"""Week 8 Experiment 7: record virtual IMU data at 100 Hz."""

from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pandas as pd

from src.sensors.imu import VirtualIMU


gym.register_envs(gymnasium_robotics)

SOURCE = Path("results/week5/dataset")
CAMERA = Path("results/week8/camera_angle")
SUMMARY = Path("results/week7/dataset_image_summary.csv")

OUT = Path("results/week8/sensor_sampling/100hz")
OUT.mkdir(parents=True, exist_ok=True)


def record_episode(episode, split):

    # Load original robot actions.
    with np.load(SOURCE / f"{episode}.npz") as f:
        seed = int(f["seed"])
        actions = f["actions"].copy()

    # Load matching Week 8 ground truth.
    truth = pd.read_csv(
        CAMERA / episode / "ground_truth.csv"
    )

    assert len(truth) == len(actions) + 1

    np.testing.assert_array_equal(
        truth["step"],
        np.arange(len(truth))
    )

    expected_xyz = truth[["x", "y", "z"]].to_numpy()

    env = gym.make("FetchPickAndPlace-v4")

    try:
        obs, _ = env.reset(seed=seed)

        sim = env.unwrapped

        assert sim.n_substeps == 20
        assert np.isclose(
            sim.model.opt.timestep, 0.002
        )

        # Locate the gripper tracking point.
        site = mujoco.mj_name2id(
            sim.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "robot0:grip"
        )

        assert site >= 0

        t0 = float(sim.data.time)

        # Our existing virtual sensor.
        imu = VirtualIMU(dt=0.01)

        records = []

        # ----------------------------------------------
        # COLLECT SENSOR READING
        # ----------------------------------------------

        def measure():

            velocity = np.zeros(
                6, dtype=np.float64
            )

            mujoco.mj_objectVelocity(
                sim.model,
                sim.data,
                mujoco.mjtObj.mjOBJ_SITE,
                site,
                velocity,
                0
            )

            # MuJoCo returns:
            # first 3 = angular velocity
            # last 3 = linear velocity
            angular = velocity[:3]
            linear = velocity[3:]

            timestamp = round(
                float(sim.data.time) - t0,
                8
            )

            reading = imu.measure(
                timestamp,
                linear,
                angular
            )

            records.append(reading)

        # ----------------------------------------------
        # RECORD EVERY 5 PHYSICS STEPS
        # ----------------------------------------------

        def recorded_step(action):

            for substep in range(sim.n_substeps):

                mujoco.mj_step(
                    sim.model,
                    sim.data
                )

                if (substep + 1) % 5 == 0:
                    measure()

        # Include initial reading at time zero.
        measure()

        np.testing.assert_allclose(
            obs["observation"][:3],
            expected_xyz[0],
            atol=1e-6,
            rtol=0
        )

        # Replace only the physics stepping method.
        sim._mujoco_step = recorded_step

        # ----------------------------------------------
        # REPLAY EPISODE
        # ----------------------------------------------

        for step, action in enumerate(
            actions, start=1
        ):

            obs, _, _, _, _ = env.step(action)

            # Confirm same gripper trajectory
            # as the Week 8 camera experiment.
            np.testing.assert_allclose(
                obs["observation"][:3],
                expected_xyz[step],
                atol=1e-6,
                rtol=0,
                err_msg=(
                    f"{episode}, step {step}: "
                    "camera label mismatch"
                )
            )

        # ----------------------------------------------
        # VALIDATE SENSOR TIMING
        # ----------------------------------------------

        frame = pd.DataFrame(records)

        expected_samples = (
            4 * len(actions) + 1
        )

        assert len(frame) == expected_samples

        np.testing.assert_allclose(
            frame["timestamp"].to_numpy(),
            np.arange(expected_samples) / 100,
            atol=1e-7,
            rtol=0
        )

        if not np.isfinite(
            frame.to_numpy(dtype=float)
        ).all():
            raise RuntimeError(
                f"Invalid sensor values: {episode}"
            )

        # ----------------------------------------------
        # SAVE EPISODE SENSOR DATA
        # ----------------------------------------------

        output = OUT / f"{episode}.csv"

        frame.to_csv(
            output,
            index=False
        )

        return {
            "episode": episode,
            "split": split,
            "control_steps": len(actions),
            "samples_100hz": len(frame),
            "duration_s": round(
                float(frame["timestamp"].iloc[-1]),
                4
            ),
            "path": output.as_posix()
        }

    finally:
        env.close()


# --------------------------------------------------
# PROCESS ALL EPISODES
# --------------------------------------------------

def main():

    summary = pd.read_csv(SUMMARY)

    rows = []

    for item in summary.itertuples(index=False):

        result = record_episode(
            str(item.episode),
            str(item.split)
        )

        rows.append(result)

        print(
            f"{result['episode']} "
            f"({result['split']}) - "
            f"{result['samples_100hz']} samples; "
            "labels PASSED",
            flush=True
        )

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT.parent / "sensor_100hz_summary.csv",
        index=False
    )

    print()
    print("100 HZ SENSOR RECORDING COMPLETE")
    print("Episodes:", len(result))
    print(
        "Samples:",
        result["samples_100hz"].sum()
    )
    print(
        "Camera ground-truth alignment: PASSED"
    )


if __name__ == "__main__":
    main()
