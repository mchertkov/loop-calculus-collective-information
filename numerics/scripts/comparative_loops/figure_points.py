"""Read approximate marker ordinates from the embedded raster figures of the two pinned PDFs."""

import hashlib, json, sys, time
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from PIL import Image


def raster(path, digest, page, size):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    return np.asarray(
        PdfReader(path)
        .pages[page]
        .images[0]
        .image.convert("RGB")
        .resize(size, Image.Resampling.LANCZOS),
        dtype=float,
    )


def center(a, x, y, radius, color):
    v = a[y - radius : y + radius + 1, x]
    mask = color(v)
    if not mask.any():
        raise ValueError("missing figure marker")
    return np.flatnonzero(mask)[[0, -1]].mean() + y - radius


def main(square, cdl):
    a = raster(
        square, "89e357d5f0b9bfea5644d2ec1d2e0b103e9f5b32aed9ca20352343c28a2372da", 10, (1050, 328)
    )
    blue = lambda v: (v[:, 2] - v[:, 0] > 55)
    orange = lambda v: (v[:, 0] - v[:, 2] > 55)
    orders = [0, 4, 6, 8, 10]
    ys = [center(a, x, y, 7, blue) for x, y in zip([895, 936, 976, 1015], [103, 163, 206, 237])]
    ys = [28] + ys  # Coincident BP symbols, center of the overplotted red square.
    logplot = lambda y: 10 ** (-2 - (y - 53) / 121)
    b = raster(
        cdl, "34289e34152f8c4d003f78fad66debf2a61d3676de01e2822d21585137fff58b", 11, (986, 690)
    )
    rows = []
    for alpha, x, zero, scale, sy, coords in [
        (
            0.1,
            132,
            574.5,
            470.0,
            355,
            [(311, 132), (379, 281), (421, 382), (448, 455), (471, 508), (489, 575)],
        ),
        (
            0.4,
            617,
            570.0,
            1400.0,
            348,
            [(795, 171), (864, 489), (905, 554), (933, 567), (955, 569), (972, 570)],
        ),
    ]:
        y = center(b, x, sy, 10, orange)
        m = [(zero - center(b, x0, y0, 5, blue)) / scale for x0, y0 in coords]
        rows.append(
            dict(alpha=alpha, single=(zero - y) / scale, mps=m, ordinate_uncertainty=2 / scale)
        )
    return dict(
        square=dict(
            orders=orders,
            connected=[logplot(y) for y in ys],
            relative_digitization_uncertainty=0.045,
            axis_description="two pixels at 121 pixels/decade",
        ),
        cdl=rows,
    )


if __name__ == "__main__":
    t = time.process_time()
    a = main(*sys.argv[1:3])
    a["cpu_s"] = time.process_time() - t
    with open(sys.argv[3], "x") as f:
        json.dump(a, f, indent=2)
