
"""Week 8, Experiment 6: controlled gripper/block occlusion."""

from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
import pandas as pd
from PIL import Image


gym.register_envs(gymnasium_robotics)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

CAMERA_NAME = "45_degree"
LEVELS = [25, 50, 75, 100]

BASE_CAMERA_DIR = Path("results/week8/camera_angle")
OUTPUT_DIR = Path("results/week8/occlusion")
SUMMARY_PATH = Path("results/week7/dataset_image_summary.csv")
EPISODE_DATA_DIR = Path("results/week5/dataset")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# CAMERA
# ---------------------------------------------------------

def make_camera():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE

    camera.lookat[:] = [1.3, 0.75, 0.45]
    camera.distance = 2.3
    camera.azimuth = 135
    camera.elevation = -30

    return camera


# ---------------------------------------------------------
# FIND GRIPPER AND BLOCK GEOMETRY
# ---------------------------------------------------------

def get_target_geom_ids(model):

    body_names = [
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            i
        ) or ""
        for i in range(model.nbody)
    ]

    gripper_bodies = {
        i
        for i, name in enumerate(body_names)
        if "gripper" in name.lower()
        or "finger" in name.lower()
    }

    block_bodies = {
        i
        for i, name in enumerate(body_names)
        if "object0" in name.lower()
    }

    gripper_geoms = [
        i
        for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in gripper_bodies
    ]

    block_geoms = [
        i
        for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) in block_bodies
    ]

    if not gripper_geoms or not block_geoms:
        raise RuntimeError(
            f"Missing target geoms: "
            f"gripper={gripper_geoms}, "
            f"block={block_geoms}"
        )

    return gripper_geoms, block_geoms


# ---------------------------------------------------------
# GENERATE SEGMENTATION MASKS
# ---------------------------------------------------------

def render_masks(
    renderer,
    model,
    data,
    camera,
    gripper_geoms,
    block_geoms
):

    renderer.enable_segmentation_rendering()

    try:
        renderer.update_scene(data, camera=camera)
        seg = renderer.render().copy()

    finally:
        renderer.disable_segmentation_rendering()

    geom_pixels = (
        seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )

    gripper_mask = geom_pixels & np.isin(
        seg[:, :, 0],
        gripper_geoms
    )

    block_mask = geom_pixels & np.isin(
        seg[:, :, 0],
        block_geoms
    )

    return gripper_mask, block_mask


# ---------------------------------------------------------
# APPLY OCCLUSION
# ---------------------------------------------------------

def apply_center_occlusion(image, mask, percent):

    """
    Black out a centered rectangle covering approximately
    the requested percentage of the target bounding box.

    This is not necessarily the exact percentage of
    visible gripper or block pixels.
    """

    ys, xs = np.where(mask)

    if len(xs) == 0:
        raise RuntimeError(
            "Occlusion target is not visible in this frame"
        )

    x0 = int(xs.min())
    x1 = int(xs.max())
    y0 = int(ys.min())
    y1 = int(ys.max())

    width = x1 - x0 + 1
    height = y1 - y0 + 1

    scale = np.sqrt(percent / 100.0)

    box_width = max(
        1,
        min(width, int(round(width * scale)))
    )

    box_height = max(
        1,
        min(height, int(round(height * scale)))
    )

    left = x0 + (width - box_width) // 2
    top = y0 + (height - box_height) // 2

    right = left + box_width
    bottom = top + box_height

    # Copy the original image.
    result = image.copy()

    # Modify only the intentional occlusion rectangle.
    result[top:bottom, left:right] = 0

    # Verify that everything outside the rectangle
    # remains exactly identical to the original image.
    comparison = result.copy()

    comparison[top:bottom, left:right] = (
        image[top:bottom, left:right]
    )

    np.testing.assert_array_equal(
        comparison,
        image
    )

    covered_pixels = box_width * box_height

    return result, covered_pixels


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():

    summary = pd.read_csv(SUMMARY_PATH)

    test_rows = summary.loc[
        summary["split"] == "test"
    ]

    test_episodes = test_rows["episode"].tolist()

    print("Camera:", CAMERA_NAME)
    print("Test episodes:", len(test_episodes))
    print("Occlusion levels:", LEVELS)
    print()

    summary_rows = []

    # -----------------------------------------------------
    # PROCESS EACH TEST EPISODE
    # -----------------------------------------------------

    for item in test_rows.itertuples(index=False):

        episode = item.episode

        print(
            "Processing",
            episode,
            flush=True
        )

        source_path = (
            EPISODE_DATA_DIR / f"{episode}.npz"
        )

        with np.load(source_path) as source:
            seed = int(source["seed"])
            actions = source["actions"].copy()

        # Use the matching Week 8 ground-truth labels.
        labels_path = (
            BASE_CAMERA_DIR
            / episode
            / "ground_truth.csv"
        )

        labels = pd.read_csv(labels_path)

        labels = (
            labels.sort_values("step")
            .reset_index(drop=True)
        )

        expected_steps = np.arange(
            len(actions) + 1
        )

        np.testing.assert_array_equal(
            labels["step"].to_numpy(),
            expected_steps
        )

        if len(labels) != int(item.num_pairs):
            raise RuntimeError(
                f"Unexpected number of frames in {episode}"
            )

        # -------------------------------------------------
        # REPLAY SIMULATION
        # -------------------------------------------------

        env = gym.make(
            "FetchPickAndPlace-v4",
            render_mode="rgb_array"
        )

        observation, info = env.reset(seed=seed)

        model = env.unwrapped.model
        data = env.unwrapped.data

        camera = make_camera()

        gripper_geoms, block_geoms = (
            get_target_geom_ids(model)
        )

        renderer = mujoco.Renderer(
            model,
            height=480,
            width=480
        )

        try:

            for step in range(len(labels)):

                if step > 0:
                    observation, _, _, _, _ = (
                        env.step(actions[step - 1])
                    )

                # Generate masks using MuJoCo segmentation.
                gripper_mask, block_mask = render_masks(
                    renderer,
                    model,
                    data,
                    camera,
                    gripper_geoms,
                    block_geoms
                )

                # IMPORTANT:
                # Load the EXACT Week 8 camera image.
                # Do not use a newly rendered RGB image.
                clean_path = (
                    BASE_CAMERA_DIR
                    / episode
                    / CAMERA_NAME
                    / f"step_{step:03d}.png"
                )

                with Image.open(clean_path) as image:
                    rgb = np.asarray(
                        image.convert("RGB")
                    ).copy()

                # -----------------------------------------
                # CREATE OCCLUDED IMAGES
                # -----------------------------------------

                targets = [
                    ("gripper", gripper_mask),
                    ("block", block_mask)
                ]

                for target_name, target_mask in targets:

                    for level in LEVELS:

                        occluded, covered_pixels = (
                            apply_center_occlusion(
                                rgb,
                                target_mask,
                                level
                            )
                        )

                        output_path = (
                            OUTPUT_DIR
                            / CAMERA_NAME
                            / target_name
                            / f"occ_{level}"
                            / episode
                            / f"step_{step:03d}.png"
                        )

                        output_path.parent.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        Image.fromarray(occluded).save(
                            output_path
                        )

                        label = labels.iloc[step]

                        summary_rows.append({
                            "episode": episode,
                            "step": step,
                            "target": target_name,
                            "occlusion_level": level,
                            "image_path": output_path.as_posix(),
                            "x": float(label["x"]),
                            "y": float(label["y"]),
                            "z": float(label["z"]),
                            "covered_pixels": covered_pixels,
                            "visible_target_pixels": int(
                                target_mask.sum()
                            )
                        })

        finally:
            renderer.close()
            env.close()

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    result = pd.DataFrame(summary_rows)

    destination = (
        OUTPUT_DIR / "occlusion_summary.csv"
    )

    result.to_csv(
        destination,
        index=False
    )

    expected = (
        int(test_rows["num_pairs"].sum())
        * 2
        * len(LEVELS)
    )

    if len(result) != expected:
        raise RuntimeError(
            f"Expected {expected} rows, "
            f"got {len(result)}"
        )

    print()
    print("OCCLUSION DATASET COMPLETE")
    print("--------------------------------")
    print("Rows saved:", len(result))
    print("Summary:", destination)
    print("Clean-image alignment by construction: PASSED")
    print(
        "Note: segmentation from a separate replay "
        "may be slightly offset."
    )


# ---------------------------------------------------------
# RUN SCRIPT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
