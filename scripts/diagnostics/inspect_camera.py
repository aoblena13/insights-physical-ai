
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="human"
)

obs, info = env.reset(seed=1001)

model = env.unwrapped.model

print("\nFETCH CAMERA INSPECTION")
print("--------------------------------")

print("Model cameras:", model.ncam)

# Inspect cameras defined in the MuJoCo model
for i in range(model.ncam):
    print(f"\nCamera {i}")
    print("Name:", model.camera(i).name)
    print("Position:", model.cam_pos[i])
    print("Field of view:", model.cam_fovy[i], "degrees")

# Open the simulation viewer
env.render()

# Inspect the active viewer camera
renderer = env.unwrapped.mujoco_renderer
viewer = renderer.viewer
camera = viewer.cam

print("\nACTIVE VIEWER CAMERA")
print("--------------------------------")
print("Camera type:", camera.type)
print("Look-at position:", np.array(camera.lookat))
print("Distance:", camera.distance)
print("Azimuth:", camera.azimuth)
print("Elevation:", camera.elevation)
print("Fixed camera ID:", camera.fixedcamid)

print("\nGRIPPER REFERENCE POINT")
print("--------------------------------")
site_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_SITE,
    "robot0:grip"
)
print(
    "Gripper XYZ:",
    env.unwrapped.data.site_xpos[site_id]
)

env.close()
