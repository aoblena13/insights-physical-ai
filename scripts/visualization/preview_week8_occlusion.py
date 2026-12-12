
from pathlib import Path
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import mujoco
from PIL import Image

gym.register_envs(gymnasium_robotics)

source = np.load("results/week5/dataset/episode_042.npz")

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array"
)

obs, info = env.reset(seed=int(source["seed"]))

# Replay to step 24
for action in source["actions"][:24]:
    obs, _, _, _, _ = env.step(action)

model = env.unwrapped.model
data = env.unwrapped.data

camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = [1.3, 0.75, 0.45]
camera.distance = 2.3
camera.azimuth = 135
camera.elevation = -30

renderer = mujoco.Renderer(model, height=480, width=480)

try:
    # Normal image
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render().copy()

    # Segmentation image: identifies visible geometry
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()

    # Identify geometry belonging to each target
    body_names = [
        mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, i
        ) or ""
        for i in range(model.nbody)
    ]

    gripper_bodies = {
        i for i, name in enumerate(body_names)
        if "gripper" in name.lower()
        or "finger" in name.lower()
    }

    block_bodies = {
        i for i, name in enumerate(body_names)
        if "object0" in name.lower()
    }

    gripper_geoms = [
        i for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in gripper_bodies
    ]

    block_geoms = [
        i for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in block_bodies
    ]

    geom_pixels = (
        seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )

    gripper_mask = geom_pixels & np.isin(
        seg[:, :, 0], gripper_geoms
    )

    block_mask = geom_pixels & np.isin(
        seg[:, :, 0], block_geoms
    )

    print("Gripper geometry IDs:", gripper_geoms)
    print("Block geometry IDs:", block_geoms)
    print("Visible gripper pixels:", int(gripper_mask.sum()))
    print("Visible block pixels:", int(block_mask.sum()))

    if not gripper_mask.any() or not block_mask.any():
        raise RuntimeError(
            "Target mask is empty. Check geometry identification."
        )

    # Preview: red = gripper, blue = block
    preview = rgb.astype(np.float32)

    for mask, color in [
        (gripper_mask, [255, 40, 40]),
        (block_mask, [40, 80, 255])
    ]:
        preview[mask] = (
            0.3 * preview[mask]
            + 0.7 * np.array(color)
        )

    folder = Path("results/week8/occlusion")
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / "target_preview.png"

    Image.fromarray(
        preview.astype(np.uint8)
    ).save(path)

    print("Saved:", path)

finally:
    renderer.close()
    env.close()
