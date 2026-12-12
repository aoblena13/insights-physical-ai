
from pathlib import Path
import gymnasium as gym
import gymnasium_robotics
import mujoco
from PIL import Image, ImageDraw

gym.register_envs(gymnasium_robotics)

env = gym.make(
    "FetchPickAndPlace-v4",
    render_mode="rgb_array"
)
env.reset(seed=1001)

model = env.unwrapped.model
data = env.unwrapped.data

renderer = mujoco.Renderer(model, height=480, width=480)

# Same target, distance, and resolution for each view.
views = {
    "front": (90, -30),
    "45_degree": (135, -30),
    "side": (180, -30),
    "overhead": (135, -89),
}

folder = Path("results/week8/camera_angle")
folder.mkdir(parents=True, exist_ok=True)

preview = Image.new("RGB", (960, 1000), "white")
draw = ImageDraw.Draw(preview)

for i, (name, (azimuth, elevation)) in enumerate(views.items()):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [1.3, 0.75, 0.45]
    camera.distance = 2.3
    camera.azimuth = azimuth
    camera.elevation = elevation

    renderer.update_scene(data, camera=camera)
    image = Image.fromarray(renderer.render().copy())

    image.save(folder / f"{name}.png")

    x = (i % 2) * 480
    y = (i // 2) * 500

    preview.paste(image, (x, y))
    draw.text((x + 10, y + 480), name, fill="black")

preview.save(folder / "camera_preview.png")

renderer.close()
env.close()

print("Saved four camera views.")
print("Preview: ", folder / "camera_preview.png")
