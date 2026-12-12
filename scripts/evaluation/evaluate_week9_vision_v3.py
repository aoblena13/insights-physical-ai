"""Evaluate Week 9 V3 (RGB + last three executed actions) in closed loop.

Place in scripts/ and run from project root in Miniforge Prompt:
    python -m scripts.evaluation.evaluate_week9_vision_v3 --episodes 3
    python -m scripts.evaluation.evaluate_week9_vision_v3 --episodes 100

Matches the Week 9 V2 protocol: same scene, seeds, four RGB frame
embeddings, oracle controller, 100-step horizon, and three-step privileged
startup. Only gripper XYZ is replaced; object XYZ and goal remain privileged.
V2 files and previous experiment results are not modified.
"""

import argparse
from collections import deque
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.evaluation import evaluate_week9_perception_control as base
from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

CHECKPOINT = Path("results/week9/day5/vision_v3/vision_actions_model.pt")
V2_CHECKPOINT = Path("results/week9/day5/vision_v2/vision_model.pt")
OUT = Path("results/week9/day5/vision_v3_control")
MAX_STEPS = 100


class ReconstructionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2060, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 6),
        )

    def forward(self, inputs):
        return self.net(inputs)


def load_estimator():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Cannot find trained V3 checkpoint: {CHECKPOINT}")
    # The V2 base module supplies the EXACT image preprocessor/encoder used
    # during the previous V2 closed-loop experiment.
    if base.MODEL_PATH.resolve() != V2_CHECKPOINT.resolve():
        raise RuntimeError(
            f"Expected scripts.evaluation.evaluate_week9_perception_control.MODEL_PATH "
            f"to point to {V2_CHECKPOINT}; got {base.MODEL_PATH}"
        )

    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if ckpt.get("input_size") != 2060 or ckpt.get("action_history_length") != 3:
        raise ValueError("V3 checkpoint metadata does not match this evaluator")

    model = ReconstructionModel()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    stats = {}
    for key, expected in (
        ("action_mean", 4), ("action_std", 4),
        ("target_mean", 6), ("target_std", 6),
    ):
        arr = np.asarray(ckpt[key], dtype=np.float32)
        if arr.shape != (expected,) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid checkpoint statistic: {key}")
        stats[key] = arr
    if (stats["action_std"] <= 0).any() or (stats["target_std"] <= 0).any():
        raise ValueError("Invalid checkpoint standard deviations")
    return model, stats


def encode_512(rgb):
    # Reuse the exact same ResNet18 preprocessing as V2's control evaluator.
    feature = base.encode_frame(rgb)
    if torch.is_tensor(feature):
        feature = feature.detach().cpu().numpy()
    feature = np.asarray(feature, dtype=np.float32).reshape(-1)
    if feature.shape != (512,) or not np.isfinite(feature).all():
        raise ValueError(f"Expected a finite 512-element frame embedding, got {feature.shape}")
    return feature


def estimate_v3(frame_history, action_history, model, stats):
    # At control step t, the images represent t-3, t-2, t-1, t.
    # The actions represent the moves t-3->t-2, t-2->t-1, t-1->t.
    assert len(frame_history) == 4 and len(action_history) == 3
    video = np.concatenate(list(frame_history), axis=0)
    actions = np.stack(list(action_history), axis=0)
    normalized_actions = (
        (actions - stats["action_mean"]) / stats["action_std"]
    ).reshape(-1)
    inputs = np.concatenate([video, normalized_actions]).astype(np.float32)
    if inputs.shape != (2060,) or not np.isfinite(inputs).all():
        raise ValueError("Invalid V3 model input")
    with torch.inference_mode():
        normalized_prediction = model(torch.from_numpy(inputs[None, :]))
    prediction = normalized_prediction.cpu().numpy()[0] * stats["target_std"] + stats["target_mean"]
    if prediction.shape != (6,) or not np.isfinite(prediction).all():
        raise ValueError("Invalid V3 prediction")
    return prediction[:3]


def run_episode(env, seed, model, stats):
    obs, _ = env.reset(seed=seed)
    controller = OracleController()
    frames = deque(maxlen=4)
    actions = deque(maxlen=3)
    details = []
    success = False
    steps_taken = 0

    for step in range(MAX_STEPS):
        # Mirror the original evaluation: image before selecting this step's action.
        rgb = env.render()
        if rgb is None:
            raise RuntimeError("Simulator rendering returned None")
        frames.append(encode_512(rgb))

        controller_obs = obs
        if len(frames) == 4:
            if len(actions) != 3:
                raise RuntimeError("Action/frame alignment error")
            xyz = estimate_v3(frames, actions, model, stats)
            actual = np.asarray(obs["observation"][:3], dtype=np.float32)
            err_cm = float(np.linalg.norm(xyz - actual) * 100)
            altered_state = obs["observation"].copy()
            altered_state[:3] = xyz
            controller_obs = dict(obs)
            controller_obs["observation"] = altered_state
            details.append({
                "seed": seed,
                "step": step,
                "phase_before_action": str(controller.phase),
                "position_error_cm": err_cm,
                "true_x": float(actual[0]), "true_y": float(actual[1]),
                "true_z": float(actual[2]),
                "predicted_x": float(xyz[0]), "predicted_y": float(xyz[1]),
                "predicted_z": float(xyz[2]),
            })

        # Record the action actually issued; it becomes available to V3
        # only on later steps. Never include the current/future action.
        action = np.asarray(controller.get_action(controller_obs), dtype=np.float32)
        if action.shape != (4,):
            raise ValueError(f"Unexpected action shape {action.shape}")
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(action.copy())
        steps_taken = step + 1

        if controller.phase == "done":
            success = bool(info.get("is_success", False))
            break
        if controller.failed or terminated or truncated:
            break

    final_error = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    episode_rmse_cm = (
        float(np.sqrt(np.mean(np.square([r["position_error_cm"] for r in details]))))
        if details else float("nan")
    )
    return {
        "seed": seed,
        "success": success,
        "steps": steps_taken,
        "final_goal_error_m": final_error,
        "perception_rmse_cm": episode_rmse_cm,
        "estimated_steps": len(details),
        "final_phase": str(controller.phase),
        "failure_reason": str(controller.failure_reason) if controller.failed else "",
    }, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--start-seed", type=int, default=2000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    model, stats = load_estimator()
    OUT.mkdir(parents=True, exist_ok=True)
    print("\nWEEK 9 — V3 ACTION-ASSISTED CLOSED-LOOP CONTROL")
    print("Checkpoint:", CHECKPOINT)
    print(f"Seeds: {args.start_seed} to {args.start_seed + args.episodes - 1}")
    print("First three steps use perfect gripper XYZ; object and goal remain privileged")

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS,
    )
    env.unwrapped.target_in_the_air = False
    records, all_details = [], []
    try:
        for i in range(args.episodes):
            seed = args.start_seed + i
            result, details = run_episode(env, seed, model, stats)
            records.append(result)
            all_details.extend(details)
            print(
                f"Seed {seed} | Success: {result['success']} | "
                f"Steps: {result['steps']} | "
                f"Final error: {result['final_goal_error_m']:.4f} m | "
                f"Position RMSE: {result['perception_rmse_cm']:.2f} cm",
                flush=True,
            )
    finally:
        env.close()

    results = pd.DataFrame(records)
    details = pd.DataFrame(all_details)
    suffix = f"{args.start_seed}_{args.episodes}"
    result_file = OUT / f"control_results_{suffix}.csv"
    detail_file = OUT / f"perception_details_{suffix}.csv"
    results.to_csv(result_file, index=False)
    details.to_csv(detail_file, index=False)

    print("\nV3 — FINAL COMPARISON")
    print(f"V3 success: {int(results['success'].sum())}/{len(results)} "
          f"({results['success'].mean() * 100:.1f}%)")
    print(f"V3 mean final goal error: {results['final_goal_error_m'].mean():.4f} m")
    if not details.empty:
        overall_rmse = np.sqrt(np.mean(details["position_error_cm"].to_numpy() ** 2))
        print(f"V3 position RMSE: {overall_rmse:.2f} cm")
    baseline_file = Path("results/week9/day5/vision_v2_control") / f"control_results_{suffix}.csv"
    if baseline_file.exists():
        baseline = pd.read_csv(baseline_file)
        baseline = baseline.loc[baseline["condition"] == "vision"]
        if len(baseline) == len(results) and set(baseline.seed) == set(results.seed):
            baseline_success = baseline["success"].astype(str).str.lower().eq("true")
            print(f"Original V2 success (same seeds): {baseline_success.mean() * 100:.1f}%")
            if len(results) == 100:
                combined = results[["seed", "success"]].merge(
                    baseline[["seed", "success"]], on="seed", suffixes=("_v3", "_v2"), validate="one_to_one"
                )
                v3_success = combined.success_v3.astype(str).str.lower().eq("true")
                v2_success = combined.success_v2.astype(str).str.lower().eq("true")
                print(f"V2 failures fixed by V3: {(~v2_success & v3_success).sum()}")
                print(f"New V3 failures: {(v2_success & ~v3_success).sum()}")
        else:
            print("V2 baseline found but seed sets differ; comparison omitted")
    print("Saved:", result_file)
    print("Saved:", detail_file)


if __name__ == "__main__":
    main()
