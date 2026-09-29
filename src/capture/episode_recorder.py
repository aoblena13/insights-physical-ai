import csv
import json
from pathlib import Path

class EpisodeRecorder:
    def __init__(self, experiment_id, seed, environment, control_rate_hz):
        self.experiment_id = experiment_id
        self.seed = seed
        self.environment = environment
        self.control_rate_hz = control_rate_hz
        self.rows = []

    def record_step(self, step, action, observation, reward, success):
        simulation_time = step / self.control_rate_hz
        obs = observation["observation"]

        gripper_x = obs[0]
        gripper_y = obs[1]
        gripper_z = obs[2]

        gripper_vx = obs[20]
        gripper_vy = obs[21]
        gripper_vz = obs[22]

        object_x = obs[3]
        object_y = obs[4]
        object_z = obs[5]

        goal = observation["desired_goal"]

        goal_x = goal[0]
        goal_y = goal[1]
        goal_z = goal[2]

        row = {
            "episode_id": self.experiment_id,
            "step": step,
            "seed": self.seed,
            "simulation_time": simulation_time,

            # x, y, z, gripper command (in order)
            "action_0": action[0],
            "action_1": action[1],
            "action_2": action[2],
            "action_3": action[3],

            "gripper_x": gripper_x,
            "gripper_y": gripper_y,
            "gripper_z": gripper_z,

            "gripper_vx_sim": gripper_vx,
            "gripper_vy_sim": gripper_vy,
            "gripper_vz_sim": gripper_vz,

            "object_x": object_x,
            "object_y": object_y,
            "object_z": object_z,

            "goal_x": goal_x,
            "goal_y": goal_y,
            "goal_z": goal_z,

            "reward": reward,
            "success": success,
        }

        self.rows.append(row)
    
    def save(self):
        if not self.rows:
            raise ValueError("No steps have been recorded.")

        output_dir = Path("data") / "raw" / self.experiment_id
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "ground_truth.csv"
        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(self.rows)

        metadata = {
            "experiment_id": self.experiment_id,
            "seed": self.seed,
            "environment": self.environment,
            "control_rate_hz": self.control_rate_hz,
        }

        metadata_path = output_dir / "metadata.json"

        with open(metadata_path, "w") as metadata_file:
            json.dump(metadata, metadata_file, indent=4)