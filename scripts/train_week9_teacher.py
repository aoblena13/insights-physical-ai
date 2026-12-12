
"""Week 9 Day 1: Train and evaluate a privileged SAC + HER policy."""

from pathlib import Path
import argparse

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import pandas as pd
import torch

from stable_baselines3 import SAC, HerReplayBuffer


gym.register_envs(gymnasium_robotics)

OUT = Path("results/week9/day1")
OUT.mkdir(parents=True, exist_ok=True)

ENV_NAME = "FetchPickAndPlace-v4"
SEED = 42
MAX_STEPS = 100

torch.set_num_threads(min(4, torch.get_num_threads()))


def make_env():
    return gym.make(
        ENV_NAME,
        max_episode_steps=MAX_STEPS
    )


def evaluate_policy(model, episodes=10):
    """Test the policy on new simulator episodes."""

    env = make_env()
    records = []

    try:
        for episode in range(episodes):

            obs, info = env.reset(
                seed=1000 + episode
            )

            ever_success = False
            total_reward = 0.0
            steps_taken = 0

            for step in range(MAX_STEPS):

                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += float(reward)
                steps_taken = step + 1

                if bool(info.get("is_success", False)):
                    ever_success = True

                if terminated or truncated:
                    break

            final_error = np.linalg.norm(
                obs["achieved_goal"] -
                obs["desired_goal"]
            )

            records.append({
                "episode": episode + 1,
                "seed": 1000 + episode,
                "success": ever_success,
                "steps": steps_taken,
                "final_goal_error_m": float(final_error),
                "total_reward": total_reward
            })

            print(
                f"Episode {episode + 1:02d} | "
                f"Success: {ever_success} | "
                f"Goal error: {final_error:.4f} m",
                flush=True
            )

    finally:
        env.close()

    results = pd.DataFrame(records)

    output = OUT / "teacher_evaluation.csv"
    results.to_csv(output, index=False)

    print("\nTEACHER POLICY EVALUATION")
    print("--------------------------------")
    print("Episodes:", episodes)
    print(
        "Success rate:",
        f"{results['success'].mean() * 100:.1f}%"
    )
    print(
        "Mean final goal error:",
        f"{results['final_goal_error_m'].mean():.4f} m"
    )
    print("Saved:", output)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--steps",
        type=int,
        default=5000
    )
    args = parser.parse_args()

    if args.steps <= 0:
        raise ValueError("Training steps must be positive")

    env = make_env()

    try:
        obs, info = env.reset(seed=SEED)

        required_keys = {
            "observation",
            "achieved_goal",
            "desired_goal"
        }

        assert required_keys.issubset(obs.keys())

        print("\nWEEK 9 - PRIVILEGED POLICY")
        print("--------------------------------")
        print("Environment:", ENV_NAME)
        print("Observation keys:", list(obs.keys()))
        print("Action space:", env.action_space)
        print("Algorithm: SAC")
        print("Replay buffer: HER")
        print("Training steps:", args.steps)

        model = SAC(
            "MultiInputPolicy",
            env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs={
                "n_sampled_goal": 4,
                "goal_selection_strategy": "future"
            },
            learning_rate=0.001,
            gamma=0.95,
            buffer_size=100000,
            batch_size=256,
            learning_starts=1000,
            policy_kwargs={
                "net_arch": [256, 256]
            },
            seed=SEED,
            device="cpu",
            verbose=1
        )

        print("\nTraining policy...", flush=True)

        model.learn(
            total_timesteps=args.steps,
            log_interval=10
        )

        model_path = OUT / "sac_her_teacher"
        model.save(str(model_path))

        print("\nModel saved:", model_path)

    finally:
        env.close()

    print("\nTesting trained policy...", flush=True)
    evaluate_policy(model, episodes=10)

    print("\nDAY 1 INITIAL TRAINING COMPLETE")


if __name__ == "__main__":
    main()
