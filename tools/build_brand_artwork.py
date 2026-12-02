"""Render the repository's artwork from a synthetic ROI and two local TrueType fonts."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = "#f9f6ed"
INK = "#18362f"
MUTED = "#506860"
LINE = "#d9dfd1"
TEAL = "#185b51"
RUST = "#a64f35"
NAVY = "#143933"

ROOT = Path(__file__).resolve().parents[1]


def mark(size=256):
    """Offset voxels and the highlighted region remain distinct at favicon scale."""
    out = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle((8, 8, 248, 248), radius=47, fill=NAVY)
    for points in (
        [(53, 126), (128, 89), (203, 126), (128, 163), (53, 126)],
        [(53, 157), (128, 120), (203, 157), (128, 194), (53, 157)],
    ):
        draw.line(points, fill="#6fb1a1", width=7, joint="curve")
    face = [(53, 95), (128, 58), (203, 95), (128, 132)]
    draw.polygon(face, fill="#d9e9da")
    draw.polygon(
        [(117, 81), (144, 81), (159, 92), (141, 105), (115, 101), (105, 89)], fill="#c76746"
    )
    return out.resize((size, size), Image.Resampling.LANCZOS)


def synthetic_slice(n, position):
    axis = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(axis, axis)
    body = (x / 0.92) ** 2 + (y / 0.86) ** 2
    roi_x = (x - 0.08 + position * 0.035) / (0.34 - 0.025 * abs(position))
    roi_y = (y + 0.07 - position * 0.03) / (0.29 - 0.018 * abs(position))
    roi = roi_x**2 + roi_y**2 + 0.18 * np.sin(6 * roi_x - 1.4 * roi_y)
    noise = np.random.default_rng(280 + position).normal(0, 0.10, (n, n))
    signal = (
        0.20
        + 0.20 * (1 - body)
        + 0.15 * (roi < 1)
        + 0.15 * np.exp(-((x + 0.34) ** 2 + 1.6 * (y + 0.3) ** 2) * 14)
        + 0.07 * np.cos(12 * x + 4 * np.sin(y * 7))
        + noise
    )
    signal = np.clip(np.where(body < 1, signal, 0.035), 0, 0.67)
    base = np.array([17, 48, 43])
    light = np.array([169, 178, 129])
    pixels = base + signal[..., None] * light
    pixels[(roi >= 0.90) & (roi <= 1.10)] = (244, 169, 120)
    return Image.fromarray(pixels.astype("uint8")).convert("RGBA")


def panel(canvas, x, y, width, height, sans):
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((x, y, x + width, y + height), radius=23, fill=NAVY)
    cx, center_y = x + width * 0.50, y + height * 0.52
    layer_width, layer_height = width * 0.76, height * 0.36
    cx += width * 0.02
    for position, delta_y in ((0, 0.16), (1, 0.01), (2, -0.14)):
        cy = center_y + height * delta_y
        left = cx - layer_width / 2
        top = cy - layer_height / 2
        plane = synthetic_slice(245, position).transform(
            (math.ceil(layer_width), math.ceil(layer_height)),
            Image.Transform.QUAD,
            (-122.5, 122.5, 122.5, 367.5, 367.5, 122.5, 122.5, -122.5),
            Image.Resampling.BICUBIC,
            fillcolor=(0, 0, 0, 0),
        )
        # Draw an x-fastest section in oblique projection. The transparent part
        # of the transformed square lets the adjacent sections remain visible.
        canvas.alpha_composite(plane, (round(left), round(top)))
        draw.line(
            [
                (cx - layer_width / 2, cy),
                (cx, cy - layer_height / 2),
                (cx + layer_width / 2, cy),
                (cx, cy + layer_height / 2),
                (cx - layer_width / 2, cy),
            ],
            fill="#76a695",
            width=2,
        )
    label = ImageFont.truetype(sans, 23)
    draw.text((x + 25, y + 22), "SYNTHETIC ROI", font=label, fill="#c6dcce", anchor="lt")
    thumb_x, thumb_y = x + width - 47, y + height - 50
    draw.line((thumb_x - 35, thumb_y, thumb_x + 14, thumb_y), fill="#d7e1ce", width=2)
    draw.line((thumb_x, thumb_y + 15, thumb_x, thumb_y - 30), fill="#d7e1ce", width=2)
    draw.ellipse((thumb_x - 3, thumb_y - 3, thumb_x + 3, thumb_y + 3), fill="#e99a71")


def cover(width, height, serif, sans, *, social=False):
    output = Image.new("RGBA", (width, height), PAPER)
    draw = ImageDraw.Draw(output)
    side = round(width * 0.052)
    draw.rectangle((0, 0, width, height), outline=LINE, width=3)
    panel_x = round(width * (0.57 if social else 0.565))
    panel(output, panel_x, side, width - panel_x - side, height - side * 2, sans)
    icon_y = round(height * (0.21 if social else 0.17))
    output.alpha_composite(mark(62), (side, icon_y))
    draw.text(
        (side + 79, icon_y + 32),
        "OPEN RESEARCH SOFTWARE",
        font=ImageFont.truetype(sans, 23),
        fill=TEAL,
        anchor="lm",
    )
    draw.text(
        (side, round(height * 0.47)),
        "radiomics",
        font=ImageFont.truetype(serif, round(width * 0.082)),
        fill=INK,
        anchor="ls",
    )
    label = ImageFont.truetype(sans, round(width * 0.025))
    draw.text(
        (side + 4, round(height * 0.53)),
        "Imaging features & validation",
        font=label,
        fill=MUTED,
        anchor="lt",
    )
    line_y = round(height * 0.73)
    draw.line((side + 4, line_y, panel_x - 38, line_y), fill=LINE, width=2)
    meta = ImageFont.truetype(sans, round(width * 0.019))
    draw.text(
        (side + 4, line_y + 26),
        "Rust core   /   Python API   /   CLI",
        font=meta,
        fill=RUST,
        anchor="lt",
    )
    return output.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serif", required=True, type=Path)
    parser.add_argument("--sans", required=True, type=Path)
    args = parser.parse_args()
    directory = ROOT / "website" / "_static" / "brand"
    directory.mkdir(parents=True, exist_ok=True)
    mark().save(directory / "mark.png", optimize=True)
    mark(64).save(directory / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    cover(1600, 490, args.serif, args.sans).save(directory / "readme-cover.png", optimize=True)
    cover(1280, 640, args.serif, args.sans, social=True).save(
        directory / "social-preview.png", optimize=True
    )


if __name__ == "__main__":
    main()
