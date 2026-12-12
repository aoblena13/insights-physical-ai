from pathlib import Path
from PIL import Image, ImageDraw
import pandas as pd

root = Path("results/week7")

best = pd.read_csv(root / "validation_best_10.csv")
worst = pd.read_csv(root / "validation_worst_10.csv")

best = best.sort_values("error_m")
worst = worst.sort_values("error_m", ascending=False)

items = (
    [("BEST", row) for _, row in best.iterrows()]
    + [("WORST", row) for _, row in worst.iterrows()]
)

width, height = 220, 245
canvas = Image.new("RGB", (width * 5, height * 4), "white")
draw = ImageDraw.Draw(canvas)

for i, (category, row) in enumerate(items):
    image = Image.open(row["image_path"]).convert("RGB")
    image.thumbnail((205, 205))

    x = (i % 5) * width
    y = (i // 5) * height

    canvas.paste(image, (x + (width - image.width) // 2, y))

    draw.text(
        (x + 5, y + 206),
        f"{category}: {row['episode']} step {int(row['step'])}",
        fill="black"
    )

    draw.text(
        (x + 5, y + 222),
        f"Error: {row['error_m'] * 100:.2f} cm",
        fill="black"
    )

output = root / "failure_comparison.png"
canvas.save(output)

print("Saved:", output)