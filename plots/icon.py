"""Small model icons for the figures: the emergently misaligned and the constitutionally trained
Qwen3-32B. icon(fig, x, y, key, h_mm): places the icon with its left-bottom corner at figure fraction (x, y), h_mm tall."""
from pathlib import Path

import numpy as np
from PIL import Image

DIR = Path(__file__).resolve().parent / "icons"
FILES = {"qwen-em": "robot_evil.png", "qwen-cai": "robot_default.png"}


def load(key):
    im = Image.open(DIR / FILES[key]).convert("RGBA")
    box = im.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
    return np.asarray(im.crop(box))


def icon(fig, x, y, key, h_mm=3.4):
    if key not in FILES:
        return 0.0
    img = load(key)
    W_mm, H_mm = fig.get_size_inches() * 25.4
    w_mm = h_mm * img.shape[1] / img.shape[0]
    ax = fig.add_axes([x, y, w_mm / W_mm, h_mm / H_mm]); ax.imshow(img, interpolation="lanczos"); ax.axis("off")
    return w_mm / W_mm                                  # its width in figure fraction
