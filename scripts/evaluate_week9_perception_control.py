
"""Week 9 Day 5: Test vision-estimated gripper position in closed-loop control."""

from pathlib import Path
from collections import deque
import argparse

import cv2
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
import torch

from torch import nn
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

from src.sim.controller import OracleController


gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day5/vision_v2_control")
OUT.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(
    "results/week9/day5/vision_v2/vision_model.pt"
)

MAX_STEPS = 100
torch.set_num_threads(min(4, torch.get_num_threads()))


# ----------------------------------------
# LOAD OUR WEEK 8 VISION MODEL
# ----------------------------------------

class ReconstructionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        return self.net(x)


checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model = ReconstructionModel()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

target_mean = np.asarray(
    checkpoint["target_mean"], dtype=np.float32
)
target_std = np.asarray(
    checkpoint["target_std"], dtype=np.float32
)

encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
encoder.fc = nn.Identity()
encoder.eval()

transform = ResNet18_Weights.DEFAULT.transforms()


# ----------------------------------------
# EXTRACT ONE VIDEO FRAME'S FEATURES
# ----------------------------------------

def encode_frame(rgb_frame):
    if rgb_frame.shape[:2] != (480, 480):
        rgb_frame = cv2.resize(
            rgb_frame,
            (480, 480),
            interpolation=cv2.INTER_AREA
        )

    image = transform(
        Image.fromarray(rgb_frame)
    ).unsqueeze(0)

    with torch.inference_mode():
        features = encoder(image).numpy()

    return features.reshape(512).astype(np.float32)


# ----------------------------------------
# ESTIMATE GRIPPER XYZ FROM 4 FRAMES
# ----------------------------------------

def estimate_gripper(history):
    assert len(history) == 4

    features = np.concatenate(
        list(history), axis=0
    ).reshape(1, 2048)

    with torch.inference_mode():
        prediction = model(
            torch.from_numpy(features)
        ).numpy()[0]

    prediction = (
        prediction * target_std + target_mean
    )

    return prediction[:3].copy()


# ----------------------------------------
# RUN ONE EPISODE
# ----------------------------------------

def run_episode(env, seed, mode):
    obs, info = env.reset(seed=seed)
    controller = OracleController()

    history = deque(maxlen=4)
    perception_errors = []
    step_records = []

    success = False
    steps_taken = 0

    for step in range(MAX_STEPS):

        # Render in BOTH conditions so the
        # simulator follows the same rendering schedule.
        rgb_frame = env.render()

        if rgb_frame is None:
            raise RuntimeError("Rendering failed")

        controller_obs = obs

        if mode == "vision":
            history.append(encode_frame(rgb_frame))

            if len(history) == 4:
                predicted_xyz = estimate_gripper(history)

                if not np.isfinite(predicted_xyz).all():
                    raise RuntimeError(
                        "Non-finite vision prediction"
                    )

                # Ground truth is used ONLY to
                # measure error, not choose actions.
                actual_xyz = obs["observation"][:3]

                error_cm = (
                    np.linalg.norm(
                        predicted_xyz - actual_xyz
                    ) * 100
                )

                perception_errors.append(error_cm)

                # Modify only gripper XYZ.
                new_state = obs["observation"].copy()
                new_state[:3] = predicted_xyz

                controller_obs = dict(obs)
                controller_obs["observation"] = new_state

                step_records.append({
                    "seed": seed,
                    "step": step,
                    "true_x": float(actual_xyz[0]),
                    "true_y": float(actual_xyz[1]),
                    "true_z": float(actual_xyz[2]),
                    "estimated_x": float(predicted_xyz[0]),
                    "estimated_y": float(predicted_xyz[1]),
                    "estimated_z": float(predicted_xyz[2]),
                    "position_error_cm": float(error_cm)
                })

        # Observation -> controller -> action
        action = controller.get_action(controller_obs)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        steps_taken = step + 1

        # Same success definition as Day 3.
        if controller.phase == "done":
            success = bool(
                info.get("is_success", False)
            )
            break

        if controller.failed or terminated or truncated:
            break

    final_error = float(
        np.linalg.norm(
            obs["achieved_goal"] - obs["desired_goal"]
        )
    )

    perception_rmse = (
        float(np.sqrt(np.mean(
            np.square(perception_errors)
        )))
        if perception_errors else float("nan")
    )

    result = {
        "seed": seed,
        "condition": mode,
        "success": success,
        "steps": steps_taken,
        "steps_to_success": (
            steps_taken if success else np.nan
        ),
        "final_goal_error_m": final_error,
        "perception_rmse_cm": perception_rmse,
        "estimated_steps": len(perception_errors),
        "final_phase": controller.phase,
        "failure_reason": (
            str(controller.failure_reason)
            if controller.failed else ""
        )
    }

    return result, step_records


# ----------------------------------------
# PAIRED COMPARISON
# ----------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes", type=int, default=100
    )
    parser.add_argument(
        "--start-seed", type=int, default=2000
    )
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("Episodes must be positive")

    env = gym.make(
        "FetchPickAndPlace-v4",
        render_mode="rgb_array",
        max_episode_steps=MAX_STEPS
    )

    # Match our successful Day 3 setting.
    env.unwrapped.target_in_the_air = False

    records = []
    diagnostics = []

    print("\nWEEK 9 DAY 5 — PERCEPTION TO CONTROL")
    print("----------------------------------------")
    print("Episodes per condition:", args.episodes)
    print("First seed:", args.start_seed)
    print("Last seed:", args.start_seed + args.episodes - 1)
    print("Replacing: gripper XYZ only")
    print("Vision startup: 3 privileged steps")

    try:
        for i in range(args.episodes):
            seed = args.start_seed + i

            baseline, _ = run_episode(
                env, seed, "perfect"
            )

            vision, rows = run_episode(
                env, seed, "vision"
            )

            records.extend([baseline, vision])
            diagnostics.extend(rows)

            print(
                f"Seed {seed} | "
                f"Perfect: {baseline['success']} | "
                f"Vision: {vision['success']} | "
                f"Vision RMSE: "
                f"{vision['perception_rmse_cm']:.2f} cm",
                flush=True
            )

    finally:
        env.close()

    df = pd.DataFrame(records)
    detail = pd.DataFrame(diagnostics)

    suffix = (
        f"{args.start_seed}_{args.episodes}"
    )

    result_path = OUT / f"control_results_{suffix}.csv"
    detail_path = OUT / f"perception_details_{suffix}.csv"

    df.to_csv(result_path, index=False)
    detail.to_csv(detail_path, index=False)

    print("\nDAY 5 — FINAL COMPARISON")
    print("----------------------------------------")

    for mode in ["perfect", "vision"]:
        subset = df[df["condition"] == mode]

        success_rate = subset["success"].mean() * 100
        mean_error = subset["final_goal_error_m"].mean()

        print(f"\n{mode.upper()}")
        print(f"Success rate: {success_rate:.1f}%")
        print(f"Mean final goal error: {mean_error:.4f} m")

        if mode == "vision":
            overall_rmse = (
                np.sqrt(np.mean(
                    detail["position_error_cm"].to_numpy() ** 2
                ))
                if len(detail) else float("nan")
            )
            print(
                f"Vision position RMSE: {overall_rmse:.2f} cm"
            )

    print("\nSaved:", result_path)
    print("Saved:", detail_path)
    print("EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
