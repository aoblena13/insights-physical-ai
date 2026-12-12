"""Week 9: test causal smoothing of V2 gripper estimates in closed-loop control.

Uses the same environment, observation replacement, and three-step privileged
startup as evaluate_week9_perception_control.py.  Original V2 results are
never overwritten.
"""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd

from scripts.evaluation import evaluate_week9_perception_control as base
from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

EXPECTED_MODEL = Path("results/week9/day5/vision_v2/vision_model.pt")
OUT = Path("results/week9/day5/vision_v2_filtered")
OUT.mkdir(parents=True, exist_ok=True)
MAX_STEPS = 100

# Prevent accidentally testing the original Week 8 V1 checkpoint.
if base.MODEL_PATH.resolve() != EXPECTED_MODEL.resolve():
    raise RuntimeError(
        f"The existing evaluation script currently loads {base.MODEL_PATH}. "
        f"Change its MODEL_PATH to {EXPECTED_MODEL} before running this test."
    )


def run_filtered_episode(env, seed, alpha):
    obs, _ = env.reset(seed=seed)
    controller = OracleController()
    history = deque(maxlen=4)
    previous_filtered = None
    details = []
    success = False
    steps_taken = 0

    for step in range(MAX_STEPS):
        # Match the earlier V2 evaluation: render before choosing each action.
        rgb = env.render()
        if rgb is None:
            raise RuntimeError("Simulator rendering failed")
        history.append(base.encode_frame(rgb))

        controller_obs = obs
        if len(history) == 4:
            raw_xyz = base.estimate_gripper(history)
            if not np.isfinite(raw_xyz).all():
                raise RuntimeError(f"Nonfinite prediction: seed {seed}, step {step}")

            # Causal exponential smoothing: no future frames or true XYZ used.
            filtered_xyz = (
                raw_xyz.copy() if previous_filtered is None
                else alpha * raw_xyz + (1.0 - alpha) * previous_filtered
            )
            previous_filtered = filtered_xyz.copy()

            actual_xyz = obs["observation"][:3]
            raw_error_cm = float(np.linalg.norm(raw_xyz - actual_xyz) * 100)
            filtered_error_cm = float(
                np.linalg.norm(filtered_xyz - actual_xyz) * 100
            )

            new_state = obs["observation"].copy()
            new_state[:3] = filtered_xyz
            controller_obs = dict(obs)
            controller_obs["observation"] = new_state

            details.append({
                "seed": seed,
                "step": step,
                "phase_before_action": controller.phase,
                "raw_error_cm": raw_error_cm,
                "filtered_error_cm": filtered_error_cm,
            })

        action = controller.get_action(controller_obs)
        obs, _, terminated, truncated, info = env.step(action)
        steps_taken = step + 1

        if controller.phase == "done":
            success = bool(info.get("is_success", False))
            break
        if controller.failed or terminated or truncated:
            break

    final_error = float(np.linalg.norm(
        obs["achieved_goal"] - obs["desired_goal"]
    ))
    return {
        "seed": seed,
        "success": success,
        "steps": steps_taken,
        "final_goal_error_m": final_error,
        "final_phase": str(controller.phase),
        "failure_reason": str(controller.failure_reason) if controller.failed else "",
    }, details


def main():
    parser = ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--start-seed", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.7)
    args = parser.parse_args()

    if args.episodes <= 0 or not (0.0 < args.alpha <= 1.0):
        raise ValueError("Use --episodes > 0 and 0 < --alpha <= 1")

    print("\nWEEK 9 — FILTERED V2 CONTROL")
    print("Using checkpoint:", EXPECTED_MODEL)
    print(f"Alpha: {args.alpha:.2f} (higher = less smoothing)")
    print("Seeds:", args.start_seed, "to", args.start_seed + args.episodes - 1)
    print("First three steps use perfect gripper state")

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS,
    )
    env.unwrapped.target_in_the_air = False
    records = []
    all_details = []
    try:
        for index in range(args.episodes):
            seed = args.start_seed + index
            result, details = run_filtered_episode(env, seed, args.alpha)
            records.append(result)
            all_details.extend(details)
            print(
                f"Seed {seed} | Success: {result['success']} | "
                f"Steps: {result['steps']} | "
                f"Final error: {result['final_goal_error_m']:.4f} m",
                flush=True,
            )
    finally:
        env.close()

    df = pd.DataFrame(records)
    detail = pd.DataFrame(all_details)
    suffix = f"a{args.alpha:.2f}_{args.start_seed}_{args.episodes}".replace(".", "p")
    result_path = OUT / f"control_{suffix}.csv"
    detail_path = OUT / f"errors_{suffix}.csv"
    df.to_csv(result_path, index=False)
    detail.to_csv(detail_path, index=False)

    print("\nFILTERED V2 — RESULTS")
    print(f"Success: {int(df['success'].sum())}/{len(df)} "
          f"({df['success'].mean() * 100:.1f}%)")
    print(f"Mean final goal error: {df['final_goal_error_m'].mean():.4f} m")
    if len(detail):
        for name in ("raw_error_cm", "filtered_error_cm"):
            rmse = np.sqrt(np.mean(detail[name].to_numpy() ** 2))
            print(f"{name} on filtered trajectories: {rmse:.2f} cm")

    # Compare task success with the original V2 controller, same seed range.
    reference = Path("results/week9/day5/vision_v2_control") / (
        f"control_results_{args.start_seed}_{args.episodes}.csv"
    )
    if reference.exists():
        raw = pd.read_csv(reference)
        raw = raw.loc[raw["condition"] == "vision"]
        expected_seeds = set(df["seed"])
        if len(raw) == len(df) and set(raw["seed"]) == expected_seeds:
            raw_success = raw["success"].astype(str).str.lower().eq("true")
            print(f"Original V2 (unfiltered): {raw_success.mean() * 100:.1f}%")
        else:
            print("Original V2 reference exists but seeds do not match")
    else:
        print("No original V2 reference CSV for this seed range")

    print("Saved:", result_path)
    print("Saved:", detail_path)


if __name__ == "__main__":
    main()
