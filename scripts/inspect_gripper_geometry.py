
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4")
obs, info = env.reset(seed=1001)

model = env.unwrapped.model
data = env.unwrapped.data

# Find the gripper reference point
site_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_SITE,
    "robot0:grip"
)

# Find the housing geometry
geom_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "robot0:gripper_link"
)

body_id = model.site_bodyid[site_id]

# Both positions are relative to the same body
grip_local = model.site_pos[site_id].copy()
housing_local = model.geom_pos[geom_id].copy()

# Offset from housing center to grip site
local_offset = grip_local - housing_local

print("\nGRIPPER LOCAL GEOMETRY")
print("--------------------------------")
print("Attached body:", model.body(body_id).name)
print("Housing local XYZ:", housing_local)
print("Grip site local XYZ:", grip_local)
print("Housing-to-grip offset:", local_offset)

print(
    "Offset distance:",
    round(np.linalg.norm(local_offset), 4),
    "m"
)

# Verify using the body's world orientation
body_rotation = data.xmat[body_id].reshape(3, 3)

estimated_grip = (
    data.geom_xpos[geom_id]
    + body_rotation @ local_offset
)

actual_grip = data.site_xpos[site_id]

print("\nOFFSET VERIFICATION")
print("--------------------------------")
print("Estimated grip XYZ:", estimated_grip)
print("Actual grip XYZ:", actual_grip)

error = np.linalg.norm(
    estimated_grip - actual_grip
)

print("Position error:", error, "m")

env.close()
