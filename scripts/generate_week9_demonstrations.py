
"""Week 9 Day 4: Generate oracle demonstration episodes."""

from pathlib import Path
import argparse
import json

import cv2
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pandas as pd

from src.sim.controller import OracleController
from src.sensors.imu import VirtualIMU

gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day4")
OUT.mkdir(parents=True, exist_ok=True)

MAX_STEPS = 100
FPS = 25
VIDEO_SIZE = (480, 480)


def state_record(step, obs, reward, phase, success):
    row = {
        "step": int(step),
        "timestamp": round(step / FPS, 4),
        "phase": str(phase),
        "reward": float(reward),
        "is_success": bool(success),
    }

    for key in ["observation", "achieved_goal", "desired_goal"]:
        for i, value in enumerate(obs[key]):
            row[f"{key}_{i}"] = float(value)

    return row


def write_frame(writer, env):
    frame = env.render()

    if frame is None:
        raise RuntimeError("Simulator render returned None")

    frame = cv2.resize(
        frame, VIDEO_SIZE,
        interpolation=cv2.INTER_AREA
    )

    writer.write(
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    )


def record_episode(env, seed):
    folder = OUT / f"episode_{seed:04d}"
    folder.mkdir(parents=True, exist_ok=True)

    required = [
        "video.mp4",
        "actions.npy",
        "states.csv",
        "imu_100hz.csv",
        "outcome.json"
    ]

    if all((folder / f).exists() for f in required):
        with open(folder / "outcome.json") as f:
            return json.load(f)

    obs, info = env.reset(seed=seed)
    controller = OracleController()
    sim = env.unwrapped

    # Match our validated table-only task.
    assert sim.target_in_the_air is False
    assert sim.n_substeps == 20
    assert np.isclose(sim.model.opt.timestep, 0.002)

    site = mujoco.mj_name2id(
        sim.model,
        mujoco.mjtObj.mjOBJ_SITE,
        "robot0:grip"
    )
    assert site >= 0

    video_path = folder / "video.mp4"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        VIDEO_SIZE
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot open MP4 video writer")

    original_step = sim._mujoco_step
    actions = []
    states = []
    imu_rows = []
    success = False
    steps_taken = 0

    try:
        # Render initial frame.
        write_frame(writer, env)

        t0 = float(sim.data.time)
        imu = VirtualIMU(dt=0.01)

        def measure_imu():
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
                float(sim.data.time) - t0, 8
            )

            imu_rows.append(
                imu.measure(
                    timestamp,
                    velocity[3:],
                    velocity[:3]
                )
            )

        def recorded_step(action):
            for substep in range(sim.n_substeps):
                mujoco.mj_step(sim.model, sim.data)

                if (substep + 1) % 5 == 0:
                    measure_imu()

        # 100 Hz sensor recording.
        measure_imu()
        sim._mujoco_step = recorded_step

        states.append(
            state_record(0, obs, 0, "initial", False)
        )

        # Observation -> policy -> action.
        for step in range(1, MAX_STEPS + 1):
            action = np.asarray(
                controller.get_action(obs),
                dtype=np.float32
            )

            assert action.shape == (4,)
            assert np.isfinite(action).all()

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Rendering after each action also matches
            # our previously validated replay procedure.
            write_frame(writer, env)

            steps_taken = step
            actions.append(action.copy())

            states.append(
                state_record(
                    step,
                    obs,
                    reward,
                    controller.phase,
                    info.get("is_success", False)
                )
            )

            if controller.phase == "done":
                success = bool(
                    info.get("is_success", False)
                )
                break

            if controller.failed or terminated or truncated:
                break

    finally:
        sim._mujoco_step = original_step
        writer.release()

    final_error = float(
        np.linalg.norm(
            obs["achieved_goal"] - obs["desired_goal"]
        )
    )

    actions = np.asarray(actions, dtype=np.float32)
    states_df = pd.DataFrame(states)
    imu_df = pd.DataFrame(imu_rows)

    # Verify correct alignment and counts.
    assert actions.shape == (steps_taken, 4)
    assert len(states_df) == steps_taken + 1
    assert len(imu_df) == 4 * steps_taken + 1

    np.testing.assert_allclose(
        imu_df["timestamp"].to_numpy(),
        np.arange(len(imu_df)) / 100,
        atol=1e-7,
        rtol=0
    )

    assert np.isfinite(actions).all()
    assert np.isfinite(
        imu_df.select_dtypes(include="number").to_numpy()
    ).all()

    np.save(folder / "actions.npy", actions)
    states_df.to_csv(folder / "states.csv", index=False)
    imu_df.to_csv(folder / "imu_100hz.csv", index=False)

    result = {
        "seed": int(seed),
        "controller": "OracleController",
        "goal_configuration": "table_only",
        "success": bool(success),
        "steps": int(steps_taken),
        "final_goal_error_m": final_error,
        "final_phase": str(controller.phase),
        "failure_reason": (
            str(controller.failure_reason)
            if controller.failed else ""
        ),
        "video_fps": FPS,
        "video_frames": steps_taken + 1,
        "imu_hz": 100,
        "imu_samples": len(imu_df)
    }

    # Write outcome last so incomplete episodes
    # are never mistaken for completed records.
    with open(folder / "outcome.json", "w") as f:
        json.dump(result, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=200
    )

    parser.add_argument(
        "--start-seed", type=int, default=3000
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("Episodes must be positive")

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS
    )

    env.unwrapped.target_in_the_air = False

    results = []

    print("\nWEEK 9 DAY 4 — DEMONSTRATIONS")
    print("--------------------------------")
    print("Episodes:", args.episodes)
    print("Starting seed:", args.start_seed)
    print("Controller: OracleController")

    try:
        for i in range(args.episodes):
            seed = args.start_seed + i
            result = record_episode(env, seed)
            results.append(result)

            # Update summary after each episode.
            pd.DataFrame(results).to_csv(
                OUT / "demonstration_summary.csv",
                index=False
            )

            print(
                f"Episode {i+1:03d} | "
                f"Seed {seed} | "
                f"Success: {result['success']} | "
                f"Steps: {result['steps']} | "
                f"Error: {result['final_goal_error_m']:.4f} m",
                flush=True
            )

    finally:
        env.close()

    df = pd.DataFrame(results)
    successful = df[df["success"]]

    print("\nDATASET GENERATION COMPLETE")
    print("--------------------------------")
    print("Total episodes:", len(df))
    print("Successful:", len(successful))
    print("Failed:", len(df) - len(successful))
    print(f"Success rate: {df['success'].mean()*100:.1f}%")
    print("Videos saved:", len(df))
    print("Total control steps:", int(df["steps"].sum()))
    print("Total IMU samples:", int(df["imu_samples"].sum()))
    print("Dataset folder:", OUT)


if __name__ == "__main__":
    main()
