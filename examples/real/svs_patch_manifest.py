"""Sample real level-0 pixel coordinates on a small, Pillow-decodable RGB Aperio slide."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from _common import sha256, write_json
from PIL import Image

from ov_radiomics.plot_style import COLORS


def sample_slide(path, slide_id, output, tile_size, grid):
    if not slide_id.strip() or tile_size < 1 or not 1 <= grid <= 32:
        raise ValueError("Supply a slide ID, positive tile size and grid count from 1 to 32.")
    with Image.open(path) as slide:
        width, height = slide.size
        if slide.format != "TIFF" or "Aperio" not in str(slide.tag_v2.get(270, "")):
            raise ValueError("Expected an Aperio TIFF with a level-0 first directory.")
        if slide.mode != "RGB" or tuple(slide.tag_v2.get(258, ())) != (8, 8, 8):
            raise ValueError("Only native 8-bit RGB is supported.")
        if slide.tag_v2.get(274, 1) != 1 or width * height > 80_000_000:
            raise ValueError("Expected a top-left-oriented level-0 image of at most 80 MP.")
        if grid * tile_size > min(width, height):
            raise ValueError("The requested grid of distinct tiles does not fit this level.")
        output.mkdir(parents=True, exist_ok=False)
        xs = ((np.arange(grid) + 0.5) * width / grid - tile_size / 2).astype(int)
        ys = ((np.arange(grid) + 0.5) * height / grid - tile_size / 2).astype(int)
        fields = ["path", "patient_id", "slide_id", "tile_id", "x0", "y0", "width0", "height0"]
        with (output / "patches.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            for row, y in enumerate(ys):
                for col, x in enumerate(xs):
                    name = f"tile-{row:02d}-{col:02d}"
                    slide.crop((x, y, x + tile_size, y + tile_size)).save(output / (name + ".png"))
                    writer.writerow(
                        [
                            name + ".png",
                            slide_id,
                            slide_id,
                            f"{slide_id}-{name}",
                            x,
                            y,
                            tile_size,
                            tile_size,
                        ]
                    )
        # Draw on a display copy so that sampled RGB bytes retain their source values.
        from PIL import ImageDraw

        thumb = slide.copy()
        thumb.thumbnail((800, 800))
        draw = ImageDraw.Draw(thumb)
        for y in ys:
            for x in xs:
                draw.rectangle(
                    (
                        x * thumb.width / width,
                        y * thumb.height / height,
                        (x + tile_size) * thumb.width / width,
                        (y + tile_size) * thumb.height / height,
                    ),
                    outline=COLORS["secondary"],
                    width=2,
                )
        thumb.save(output / "sample-locations.png")
    write_json(
        output / "sampling.json",
        dict(
            source_sha256=sha256(path),
            size=[width, height],
            grid=grid,
            tile_size=tile_size,
            tile_count=grid**2,
            level=0,
            cohort_unit="source_slide",
            identity_scope="source-image",
            spatial_unit="pixel",
            sampling="cell centers of a regular grid, independent of color and outcomes",
        ),
    )
    step = max(1, math.ceil(max(width, height) / 800))
    canvas = dict(
        width=math.ceil(width / step),
        height=math.ceil(height / step),
        origin0=[0, 0],
        pixel_size0=[step, step],
    )
    write_json(output / "canvas.json", {slide_id: canvas})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide", type=Path, required=True)
    parser.add_argument("--slide-id", required=True, help="Source slide grouping key")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--grid", type=int, default=4, help="Grid cells per axis")
    args = parser.parse_args()
    sample_slide(args.slide, args.slide_id, args.output, args.tile_size, args.grid)
