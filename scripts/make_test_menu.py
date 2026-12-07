"""Create a clear menu image for an end-to-end upload test."""
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont


def font(size):
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


image = Image.new("RGB", (1600, 1300), "white")
draw = ImageDraw.Draw(image)
draw.text((90, 70), "GARDEN BISTRO - TEST MENU", fill="black", font=font(58))
draw.text((90, 160), "All prices in USD", fill="black", font=font(42))
dishes = [
    ("Tomato Soup", "6.00", "Vegetarian. Tomato and basil."),
    ("Grilled Chicken", "12.00", "Chicken with rice. Not spicy."),
    ("Mushroom Pasta", "10.00", "Vegetarian pasta. Contains milk."),
    ("Chili Tofu", "9.00", "Spicy tofu with vegetables."),
]
for index, (name, price, description) in enumerate(dishes):
    y = 290 + index * 220
    draw.text((90, y), name, fill="black", font=font(48))
    draw.text((1240, y), price, fill="black", font=font(48))
    draw.text((90, y + 80), description, fill="black", font=font(36))
image.save(sys.argv[1] if len(sys.argv) > 1 else "/tmp/deployment_test_menu.png")
