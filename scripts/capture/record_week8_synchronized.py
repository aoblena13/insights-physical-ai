
"""Week 8 Experiment 7: synchronized video, IMU and XYZ."""

from pathlib import Path
import argparse

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pandas as pd
from PIL import Image

from src.sensors.imu import VirtualIMU

gym.register_envs(gymnasium_robotics)

SOURCE = Path("results/week5/dataset")
SUMMARY = Path("results/week7/dataset_image_summary.csv")
OUTPUT = Path("results/week8/sensor_sampling/synchronized")


def make_camera():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [1.3, 0.75, 0.45]
    camera.distance = 2.3
    camera.azimuth = 135
    camera.elevation = -30
    return camera


def record_episode(episode):

    with np.load(SOURCE / f"{episode}.npz") as f:
        seed = int(f["seed"])
        actions = f["actions"].copy()

    output = OUTPUT / episode
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make("FetchPickAndPlace-v4")

    try:
        observation, _ = env.reset(seed=seed)
        sim = env.unwrapped

        assert sim.n_substeps == 20
        assert np.isclose(sim.model.opt.timestep, 0.002)

        site_id = mujoco.mj_name2id(
            sim.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "robot0:grip"
        )
        assert site_id >= 0

        renderer = mujoco.Renderer(
            sim.model, height=480, width=480
        )

        try:
            camera = make_camera()
            t0 = float(sim.data.time)

            imu = VirtualIMU(dt=0.01)
            sensor_rows = []
            truth_rows = []

            # --------------------------------------
            # RECORD A VIRTUAL IMU MEASUREMENT
            # --------------------------------------

            def record_sensor():
                spatial = np.zeros(6, dtype=np.float64)

                mujoco.mj_objectVelocity(
                    sim.model,
                    sim.data,
                    mujoco.mjtObj.mjOBJ_SITE,
                    site_id,
                    spatial,
                    0
                )

                timestamp = round(
                    float(sim.data.time) - t0, 8
                )

                reading = imu.measure(
                    timestamp,
                    spatial[3:],
                    spatial[:3]
                )

                sensor_rows.append(reading)

            # --------------------------------------
            # RECORD FRAME AND EXACT POSITION
            # --------------------------------------

            def record_frame(step, obs):
                timestamp = round(
                    float(sim.data.time) - t0, 8
                )

                renderer.update_scene(
                    sim.data, camera=camera
                )

                image = renderer.render().copy()

                Image.fromarray(image).save(
                    frames_dir / f"step_{step:03d}.png"
                )

                xyz = obs["observation"][:3]

                truth_rows.append({
                    "step": step,
                    "timestamp": timestamp,
                    "x": float(xyz[0]),
                    "y": float(xyz[1]),
                    "z": float(xyz[2])
                })

            # --------------------------------------
            # REPLACE PHYSICS STEPPING
            # --------------------------------------

            def recorded_step(action):
                for substep in range(sim.n_substeps):
                    mujoco.mj_step(
                        sim.model, sim.data
                    )

                    if (substep + 1) % 5 == 0:
                        record_sensor()

            sim._mujoco_step = recorded_step

            # Record initial state at time 0.
            record_sensor()
            record_frame(0, observation)

            # --------------------------------------
            # REPLAY ROBOT ACTIONS
            # --------------------------------------

            for step, action in enumerate(
                actions, start=1
            ):
                observation, _, _, _, _ = env.step(
                    action
                )

                record_frame(step, observation)

            # --------------------------------------
            # VALIDATE MATCHING TIMESTAMPS
            # --------------------------------------

            sensors = pd.DataFrame(sensor_rows)
            truth = pd.DataFrame(truth_rows)

            assert len(sensors) == 4 * len(actions) + 1
            assert len(truth) == len(actions) + 1

            np.testing.assert_allclose(
                sensors["timestamp"],
                np.arange(len(sensors)) * 0.01,
                atol=1e-7,
                rtol=0
            )

            np.testing.assert_allclose(
                truth["timestamp"],
                np.arange(len(truth)) * 0.04,
                atol=1e-7,
                rtol=0
            )

            np.testing.assert_allclose(
                sensors["timestamp"].to_numpy()[::4],
                truth["timestamp"].to_numpy(),
                atol=1e-7,
                rtol=0
            )

            sensors.to_csv(
                output / "imu_100hz.csv", index=False
            )
            truth.to_csv(
                output / "ground_truth.csv", index=False
            )

            print(f"\nEpisode: {episode}")
            print("Camera frames:", len(truth))
            print("IMU samples:", len(sensors))
            print("Timestamp alignment: PASSED")
            print("Saved to:", output)

        finally:
            renderer.close()

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all:
        summary = pd.read_csv(SUMMARY)
        episodes = summary["episode"].astype(str).tolist()
    else:
        episodes = ["episode_060"]

    for episode in episodes:
        record_episode(episode)

    print("\nSYNCHRONIZED RECORDING COMPLETE")


if __name__ == "__main__":
    main()
