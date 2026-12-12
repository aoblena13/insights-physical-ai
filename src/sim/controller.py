
import numpy as np


class OracleController:
    def __init__(self):
        self.phase = "approach"
        self.phase_steps = 0
        self.lift_z = None
        self.failed = False
        self.failure_reason = None

        self.gain = 6.0
        self.tolerance = 0.02

    def move_toward(self, current, target, gripper):
        error = target - current

        movement = np.clip(
            self.gain * error, -1.0, 1.0
        )

        action = np.array(
            [*movement, gripper],
            dtype=np.float32
        )

        distance = np.linalg.norm(error)
        return action, distance

    def advance(self, phase):
        self.phase = phase
        self.phase_steps = 0

    def get_action(self, obs):
        state = obs["observation"]

        gripper_pos = state[0:3]
        block_pos = state[3:6]
        goal_pos = obs["desired_goal"]

        self.phase_steps += 1

        # Default: stay still, keep gripper open
        action = np.array(
            [0, 0, 0, 1], dtype=np.float32
        )

        # PHASE 1: Approach above block
        if self.phase == "approach":
            target = block_pos.copy()
            target[2] += 0.10

            action, distance = self.move_toward(
                gripper_pos, target, 1.0
            )

            if distance < self.tolerance:
                self.advance("descend")

        # PHASE 2: Descend to grasp
        elif self.phase == "descend":
            target = block_pos.copy()
            target[2] += 0.005

            action, distance = self.move_toward(
                gripper_pos, target, 1.0
            )

            if distance < 0.015:
                self.advance("grasp")

        # PHASE 3: Close gripper
        elif self.phase == "grasp":
            action[3] = -1.0

            if self.phase_steps >= 8:
                self.lift_z = gripper_pos[2] + 0.15
                self.advance("lift")

        # PHASE 4: Lift block
        elif self.phase == "lift":
            target = gripper_pos.copy()
            target[2] = self.lift_z

            action, distance = self.move_toward(
                gripper_pos, target, -1.0
            )

            if distance < self.tolerance:
                if block_pos[2] < 0.46:
                    self.failed = True
                    self.failure_reason = "Failed grasp"
                    self.advance("failed")
                else:
                    self.advance("transport")

        # PHASE 5: Transport to goal
        elif self.phase == "transport":
            # Move block horizontally toward goal
            # while maintaining its current height.
            block_target = goal_pos.copy()
            block_target[2] = block_pos[2]

            target = (
                gripper_pos + block_target - block_pos
            )

            action, _ = self.move_toward(
                gripper_pos, target, -1.0
            )

            horizontal_error = np.linalg.norm(
                goal_pos[:2] - block_pos[:2]
            )

            if horizontal_error < 0.025:
                self.advance("lower")

        # PHASE 6: Lower toward goal
        elif self.phase == "lower":
            target = (
                gripper_pos + goal_pos - block_pos
            )

            action, _ = self.move_toward(
                gripper_pos, target, -1.0
            )

            goal_error = np.linalg.norm(
                goal_pos - block_pos
            )

            if goal_error < 0.025:
                self.advance("release")

        # PHASE 7: Release block
        elif self.phase == "release":
            action[3] = 1.0

            if self.phase_steps >= 8:
                self.advance("done")

        elif self.phase == "done":
            action[:] = 0.0
            action[3] = 1.0

        elif self.phase == "failed":
            action[:] = 0.0
            action[3] = 1.0

        return action
