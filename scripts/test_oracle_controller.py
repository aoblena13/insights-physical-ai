
import gymnasium as gym
import gymnasium_robotics
import numpy as np

from src.sim.controller import OracleController

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array",
    max_episode_steps=100
)

obs, info = env.reset(seed=42)

controller = OracleController()

print("\nORACLE CONTROLLER TEST")
print("--------------------------")

last_phase = controller.phase
success = False
steps_run = 0

try:
    for step in range(1, 101):
        steps_run = step
        action = controller.get_action(obs)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        if controller.phase != last_phase:
            print(
                f"Step {step}: "
                f"{last_phase} -> {controller.phase}"
            )
            last_phase = controller.phase

        block = obs["achieved_goal"]
        goal = obs["desired_goal"]

        distance = np.linalg.norm(block - goal)

        # Success requires a completed release.
        if controller.phase == "done":
            success = bool(
                info.get("is_success", False)
            )
            break

        if controller.failed or terminated or truncated:
            break

    block = obs["achieved_goal"]
    goal = obs["desired_goal"]

    final_error = np.linalg.norm(block - goal)

    print("\nRESULTS")
    print("--------------------------")
    print("Steps:", steps_run)
    print("Final phase:", controller.phase)
    print(f"Final goal error: {final_error:.4f} m")
    print("Success:", success)

    if controller.failed:
        print("Failure reason:",
              controller.failure_reason)
    elif not success:
        print("Episode incomplete or timed out")

finally:
    env.close()
