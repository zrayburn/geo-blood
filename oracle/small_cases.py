"""Records small reference cases from SciPy, scikit-image, Pillow, pyproj, tifffile and Shapely as Blood tests.

    python oracle/small_cases.py OUT_DIR      # writes OUT_DIR/pkg/<name>/reference_tests.blood

Run it with the versions in requirements.txt. The seed is fixed, so the output only changes when a
case or a library version does. Edit the cases here, never in the generated files.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon, box, mapping
from shapely.ops import nearest_points
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

rng = np.random.default_rng(20261223)
files: dict[str, list[str]] = {}


def lit(a, kind):
    a = np.asarray(a).ravel()
    if kind in ("f64", "f32"):
        cells = []
        for v in a:
            if np.isnan(v):
                cells.append(f"std.{kind}.NAN")
            elif np.isposinf(v):
                cells.append(f"std.{kind}.INFINITY")
            elif np.isneginf(v):
                cells.append(f"-std.{kind}.INFINITY")
            else:
                cells.append(f"{float(v)!r}")
    else:
        cells = [str(int(v)) for v in a]
    if not cells[0].startswith(("std.", "-std.")):
        cells[0] += {"f64": "f64", "f32": "f32"}.get(kind, kind)
    return f"[{', '.join(cells)}]"


def case(pkg, title, body):
    files.setdefault(pkg, []).append(f'test "{title}" {{\n' + "".join(f"    {x}\n" for x in body) + "}\n")


def close(got, want, tol):
    return [f"for i in 0..{want}.len() {{ assert ({got}[i] - {want}[i]).abs() <= {tol} }}"]


# No-zero masks: SciPy 1.17.1 returns finite distances to an implicit (row -1, col 0) cell;
# raster.edt documents its own +inf/NONE sentinel instead, checked in pkg/raster/raster_tests.blood.
_nozero_dist, (_nozero_ri, _nozero_ci) = ndimage.distance_transform_edt(
    np.ones((2, 3), np.uint8), sampling=(30.0, 20.0), return_indices=True)
assert (_nozero_ri == -1).all() and (_nozero_ci == 0).all()

for n, (r, c, sy, sx, zeros) in enumerate([(5, 7, 30.0, 20.0, 4), (6, 6, 1.0, 1.0, 5), (1, 8, 10.0, 10.0, 2)]):
    mask = np.ones((r, c), np.uint8)
    mask.ravel()[rng.choice(r * c, zeros, replace=False)] = 0
    dist, (ri, ci) = ndimage.distance_transform_edt(mask, sampling=(sy, sx), return_indices=True)
    case("raster", f"edt matches scipy, {r}x{c} at {sy} by {sx}", [
        f"let mask: Vec<u8> = {lit(mask, 'u8')}",
        f"let want: Vec<f64> = {lit(dist, 'f64')}",
        f"let near: Vec<u32> = {lit(ri * c + ci, 'u32')}",
        f"let dist: Vec<f64> = Vec.filled({r * c}, 0.0f64)",
        f"let idx: Vec<u32> = Vec.filled({r * c}, 0u32)",
        f"raster.edt(mask, {r}, {c}, {sy}, {sx}, mut dist, mut idx)?",
        "assert idx == near",
        *close("dist", "want", "1e-12")])

mask = (rng.random((7, 9)) < 0.42).astype(np.uint8)
labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
case("raster", "label8 matches scipy", [
    f"let mask: Vec<u8> = {lit(mask, 'u8')}",
    f"let want: Vec<i32> = {lit(labels, 'i32')}",
    f"let out: Vec<i32> = Vec.filled({mask.size}, 0i32)",
    f"assert raster.label8(mask, 7, 9, mut out)? == {count}",
    "assert out == want"])

z = np.round(rng.random((6, 5)) * 200, 2).astype(np.float32)
smooth = ndimage.uniform_filter(z, size=(3, 5), mode="nearest")
case("raster", "uniform_filter matches scipy on float32 with mode nearest", [
    f"let z: Vec<f64> = {lit(z, 'f64')}",
    f"let want: Vec<f64> = {lit(smooth, 'f64')}",
    "let out: Vec<f64> = Vec.filled(30, 0.0f64)",
    "raster.uniform_filter(z, 6, 5, 3, 5, mut out)?",
    "assert out == want"])

rr, cc = np.mgrid[0:32, 0:32]
trend = (30.0 + 0.02 * rr + 0.07 * cc).astype(np.float32)
smooth = ndimage.uniform_filter(trend, size=(9, 9), mode="nearest")
case("raster", "uniform_filter matches scipy on a float32 smooth trend around 30 with 9x9 mode nearest", [
    f"let z: Vec<f64> = {lit(trend, 'f64')}",
    f"let want: Vec<f64> = {lit(smooth, 'f64')}",
    "let out: Vec<f64> = Vec.filled(1024, 0.0f64)",
    "raster.uniform_filter(z, 32, 32, 9, 9, mut out)?",
    "assert out == want"])

# uniform_filter_f64 against SciPy on float64 input, with its own generator so no other case moves.
urng = np.random.default_rng(20270101)
for title, r, c, size, z in [
    ("an odd window", 5, 6, (3, 5), urng.random((5, 6)) * 200),
    ("an even window", 6, 5, (4, 2), urng.random((6, 5)) * 200),
    ("UTM-scale values", 4, 7, (3, 4), 4.4e6 + urng.random((4, 7))),
    ("a window larger than the grid", 3, 4, (9, 12), urng.normal(size=(3, 4)) * 1000),
]:
    smooth = ndimage.uniform_filter(z, size=size, mode="nearest")
    case("raster", f"uniform_filter_f64 matches scipy on float64, {title}", [
        f"let z: Vec<f64> = {lit(z, 'f64')}",
        f"let want: Vec<f64> = {lit(smooth, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({r * c}, 0.0f64)",
        f"raster.uniform_filter_f64(z, {r}, {c}, {size[0]}, {size[1]}, mut out)?",
        "assert out == want"])

# An axis of size 1 is not filtered, so NaN and -0.0 stay in their lines.
z = np.array([[1.5, 2.25, np.nan, 4.0], [5.0, -0.0, 7.5, 8.0], [9.0, 10.5, 11.0, 12.25]], np.float32)
for size in [(1, 3), (3, 1)]:
    smooth = ndimage.uniform_filter(z, size=size, mode="nearest")
    case("raster", f"uniform_filter matches scipy on float32 with size {size[0]} by {size[1]}, NaN and -0.0", [
        f"let z: Vec<f64> = {lit(z, 'f64')}",
        f"let want: Vec<f64> = {lit(smooth, 'f64')}",
        "let out: Vec<f64> = Vec.filled(12, 0.0f64)",
        f"raster.uniform_filter(z, 3, 4, {size[0]}, {size[1]}, mut out)?",
        "for i in 0..want.len() {",
        "    if want[i].is_nan() { assert out[i].is_nan() } else { assert std.f64.to_bits(out[i]) == std.f64.to_bits(want[i]) }",
        "}"])

cost = np.round(1 + rng.random((6, 8)) * 9, 3)
path, _ = None, None
mcp = MCP_Geometric(cost, sampling=(10.0, 7.0))
mcp.find_costs([(0, 0)], [(5, 7)])
path = [r * 8 + c for r, c in mcp.traceback((5, 7))]
case("costpath", "least_cost matches scikit-image", [
    f"let cost: Vec<f64> = {lit(cost, 'f64')}",
    f"let want: Vec<u32> = {lit(path, 'u32')}",
    "let path: Vec<u32> = Vec.filled(48, 0u32)",
    "let n = costpath.least_cost(cost, 6, 8, 10.0, 7.0, 0, 47, mut path)?",
    "assert n.to_u64() == want.len()",
    "for i in 0..want.len() { assert path[i] == want[i] }"])

im = Image.new("L", (14, 11), 0)
d = ImageDraw.Draw(im)
star, hole, line = [(1, 1), (12, 3), (9, 9), (5, 5), (2, 10)], [(4, 3), (8, 4), (6, 6)], [(0, 10), (7, 8), (13, 10)]
d.polygon(star, fill=1, outline=1)
d.polygon(hole, fill=0, outline=0)
d.line(line, fill=1, width=1)
case("draw", "polygon, hole and line match Pillow", [
    f"let ops: Vec<i32> = {lit([0, 1, 5, 0, 0, 3, 1, 1, 3], 'i32')}",
    f"let pts: Vec<i32> = {lit(star + hole + line, 'i32')}",
    f"let want: Vec<u8> = {lit(np.asarray(im), 'u8')}",
    "let out: Vec<u8> = Vec.filled(154, 0u8)",
    "draw.draw(ops, pts, 11, 14, mut out)?",
    "assert out == want"])


def draw_record(title, rows, cols, shapes):
    im = Image.new("L", (cols, rows), 0)
    d = ImageDraw.Draw(im)
    ops, pts = [], []
    for kind, ink, xy in shapes:
        if kind == 0:
            d.polygon(xy, fill=ink, outline=ink)
        elif kind == 1:
            d.line(xy, fill=ink, width=1)
        else:
            d.point(xy[0], fill=ink)
        ops.extend([kind, ink, len(xy)])
        for x, y in xy:
            pts.extend([x, y])
    case("draw", title, [
        f"let ops: Vec<i32> = {lit(ops, 'i32')}",
        f"let pts: Vec<i32> = {lit(pts, 'i32')}",
        f"let want: Vec<u8> = {lit(np.asarray(im), 'u8')}",
        f"let out: Vec<u8> = Vec.filled({rows * cols}, 0u8)",
        f"draw.draw(ops, pts, {rows}, {cols}, mut out)?",
        "assert out == want"])


draw_record("shapes partly outside the canvas match Pillow", 9, 11, [
    (0, 1, [(-3, -2), (6, -2), (6, 5), (-3, 5)]),
    (0, 2, [(5, 4), (14, 4), (14, 11), (5, 11)]),
    (1, 3, [(-4, 3), (14, 7)]),
    (1, 4, [(2, -3), (8, 12)]),
])
draw_record("shapes fully outside the canvas match Pillow", 6, 8, [
    (0, 1, [(-10, -10), (-2, -10), (-2, -2), (-10, -2)]),
    (0, 2, [(20, 20), (30, 20), (30, 30), (20, 30)]),
    (0, 3, [(2, -9), (7, -9), (7, -1), (2, -1)]),
    (0, 4, [(2, 8), (7, 8), (7, 15), (2, 15)]),
    (1, 5, [(-5, 1), (-1, 6)]),
    (1, 6, [(9, 1), (15, 4)]),
    (1, 7, [(-5, -5), (-1, -1)]),
    (1, 8, [(10, 10), (15, 15)]),
    (2, 9, [(-1, -1)]),
])
draw_record("bottom-row polygon edges match Pillow", 2, 2, [
    (0, 7, [(-1, 1), (1, 2), (1, -2)]),
])
draw_record("zero-area polygons match Pillow", 10, 12, [
    (0, 1, [(2, 2), (9, 2), (5, 2), (2, 2)]),
    (0, 2, [(1, 4), (1, 9), (1, 6), (1, 4)]),
    (0, 3, [(2, 5), (6, 9), (4, 7), (2, 5)]),
    (0, 4, [(10, 2), (10, 2), (10, 2)]),
    (0, 5, [(8, 5), (8, 5)]),
])
draw_record("single-point and zero-length lines match Pillow", 7, 9, [
    (1, 1, [(2, 2)]),
    (1, 255, [(8, 6)]),
    (1, 7, [(-2, 3)]),
    (1, 9, [(4, 5), (4, 5)]),
])

ll = [(-91.13, 32.41), (-93.0, 31.0), (-89.95, 35.5), (-92.2, -12.75)]
en = pyproj.Transformer.from_crs(4326, 32615, always_xy=True).transform(*zip(*ll))
case("utm", "utm_forward matches PROJ in zone 15 north", [
    f"let xy: Vec<f64> = {lit(ll, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en, 1), 'f64')}",
    "utm.utm_forward(15, false, mut xy)?",
    *close("xy", "want", "1e-6")])

ll_s = [(-92.2, -12.75), (-89.95, -35.5), (-91.13, -60.0), (-93.0, -80.0)]
en_s = pyproj.Transformer.from_crs(4326, 32715, always_xy=True).transform(*zip(*ll_s))
case("utm", "utm_forward south matches PROJ in zone 15", [
    f"let xy: Vec<f64> = {lit(ll_s, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_s, 1), 'f64')}",
    "utm.utm_forward(15, true, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_ll = pyproj.Transformer.from_crs(32615, 4326, always_xy=True).transform(*en)
case("utm", "utm_inverse matches PROJ in zone 15 north", [
    f"let xy: Vec<f64> = {lit(np.stack(en, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll, 1), 'f64')}",
    "utm.utm_inverse(15, false, mut xy)?",
    *close("xy", "want", "1e-9")])

inv_ll_s = pyproj.Transformer.from_crs(32715, 4326, always_xy=True).transform(*en_s)
case("utm", "utm_inverse south matches PROJ in zone 15", [
    f"let xy: Vec<f64> = {lit(np.stack(en_s, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll_s, 1), 'f64')}",
    "utm.utm_inverse(15, true, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_pole_n = [(-93.0, 84.0), (-93.0, 89.99999), (-93.0, 90.0)]
en_pole_n = pyproj.Transformer.from_crs(4326, 32615, always_xy=True).transform(*zip(*ll_pole_n))
inv_pole_n = pyproj.Transformer.from_crs(32615, 4326, always_xy=True).transform(*en_pole_n)
case("utm", "utm_inverse matches PROJ at 84 N, 89.99999 N and the north pole", [
    f"let xy: Vec<f64> = {lit(np.stack(en_pole_n, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_pole_n, 1), 'f64')}",
    "utm.utm_inverse(15, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_pole_s = [(-93.0, -84.0), (-93.0, -89.99999), (-93.0, -90.0)]
en_pole_s = pyproj.Transformer.from_crs(4326, 32715, always_xy=True).transform(*zip(*ll_pole_s))
inv_pole_s = pyproj.Transformer.from_crs(32715, 4326, always_xy=True).transform(*en_pole_s)
case("utm", "utm_inverse south matches PROJ at 84 S, 89.99999 S and the south pole", [
    f"let xy: Vec<f64> = {lit(np.stack(en_pole_s, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_pole_s, 1), 'f64')}",
    "utm.utm_inverse(15, true, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_1 = [(-179.9, 10.0), (179.9, 10.0), (-179.5, -20.0), (179.5, -20.0)]
en_1 = pyproj.Transformer.from_crs(4326, 32601, always_xy=True).transform(*zip(*ll_1))
case("utm", "utm_forward matches PROJ in zone 1 across the antimeridian", [
    f"let xy: Vec<f64> = {lit(ll_1, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_1, 1), 'f64')}",
    "utm.utm_forward(1, false, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_ll_1 = pyproj.Transformer.from_crs(32601, 4326, always_xy=True).transform(*en_1)
case("utm", "utm_inverse matches PROJ in zone 1 across the antimeridian", [
    f"let xy: Vec<f64> = {lit(np.stack(en_1, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll_1, 1), 'f64')}",
    "utm.utm_inverse(1, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_60 = [(179.9, 10.0), (-179.9, 10.0), (179.5, -20.0), (-179.5, -20.0)]
en_60 = pyproj.Transformer.from_crs(4326, 32660, always_xy=True).transform(*zip(*ll_60))
case("utm", "utm_forward matches PROJ in zone 60 across the antimeridian", [
    f"let xy: Vec<f64> = {lit(ll_60, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_60, 1), 'f64')}",
    "utm.utm_forward(60, false, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_ll_60 = pyproj.Transformer.from_crs(32660, 4326, always_xy=True).transform(*en_60)
case("utm", "utm_inverse matches PROJ in zone 60 across the antimeridian", [
    f"let xy: Vec<f64> = {lit(np.stack(en_60, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll_60, 1), 'f64')}",
    "utm.utm_inverse(60, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_seam_1n = [(-180.0, 0.0), (180.0, 0.0)]
en_seam_1n = pyproj.Transformer.from_crs(4326, 32601, always_xy=True).transform(*zip(*ll_seam_1n))
case("utm", "utm_forward matches PROJ at +/-180 in zone 1 north", [
    f"let xy: Vec<f64> = {lit(ll_seam_1n, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_seam_1n, 1), 'f64')}",
    "utm.utm_forward(1, false, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_seam_1n = pyproj.Transformer.from_crs(32601, 4326, always_xy=True).transform(*en_seam_1n)
case("utm", "utm_inverse matches PROJ at +/-180 in zone 1 north", [
    f"let xy: Vec<f64> = {lit(np.stack(en_seam_1n, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_seam_1n, 1), 'f64')}",
    "utm.utm_inverse(1, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_seam_60n = [(-180.0, 0.0), (180.0, 0.0)]
en_seam_60n = pyproj.Transformer.from_crs(4326, 32660, always_xy=True).transform(*zip(*ll_seam_60n))
case("utm", "utm_forward matches PROJ at +/-180 in zone 60 north", [
    f"let xy: Vec<f64> = {lit(ll_seam_60n, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_seam_60n, 1), 'f64')}",
    "utm.utm_forward(60, false, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_seam_60n = pyproj.Transformer.from_crs(32660, 4326, always_xy=True).transform(*en_seam_60n)
case("utm", "utm_inverse matches PROJ at +/-180 in zone 60 north", [
    f"let xy: Vec<f64> = {lit(np.stack(en_seam_60n, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_seam_60n, 1), 'f64')}",
    "utm.utm_inverse(60, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_seam_1s = [(-180.0, -10.0), (180.0, -10.0)]
en_seam_1s = pyproj.Transformer.from_crs(4326, 32701, always_xy=True).transform(*zip(*ll_seam_1s))
case("utm", "utm_forward south matches PROJ at +/-180 in zone 1", [
    f"let xy: Vec<f64> = {lit(ll_seam_1s, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_seam_1s, 1), 'f64')}",
    "utm.utm_forward(1, true, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_seam_1s = pyproj.Transformer.from_crs(32701, 4326, always_xy=True).transform(*en_seam_1s)
case("utm", "utm_inverse south matches PROJ at +/-180 in zone 1", [
    f"let xy: Vec<f64> = {lit(np.stack(en_seam_1s, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_seam_1s, 1), 'f64')}",
    "utm.utm_inverse(1, true, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_seam_60s = [(-180.0, -10.0), (180.0, -10.0)]
en_seam_60s = pyproj.Transformer.from_crs(4326, 32760, always_xy=True).transform(*zip(*ll_seam_60s))
case("utm", "utm_forward south matches PROJ at +/-180 in zone 60", [
    f"let xy: Vec<f64> = {lit(ll_seam_60s, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_seam_60s, 1), 'f64')}",
    "utm.utm_forward(60, true, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_seam_60s = pyproj.Transformer.from_crs(32760, 4326, always_xy=True).transform(*en_seam_60s)
case("utm", "utm_inverse south matches PROJ at +/-180 in zone 60", [
    f"let xy: Vec<f64> = {lit(np.stack(en_seam_60s, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_seam_60s, 1), 'f64')}",
    "utm.utm_inverse(60, true, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_33n = [(10.0, 78.0), (15.0, 78.0), (20.0, 78.0)]
en_33n = pyproj.Transformer.from_crs(4326, 32633, always_xy=True).transform(*zip(*ll_33n))
case("utm", "utm_forward matches PROJ in zone 33 near 78 N", [
    f"let xy: Vec<f64> = {lit(ll_33n, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_33n, 1), 'f64')}",
    "utm.utm_forward(33, false, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_ll_33n = pyproj.Transformer.from_crs(32633, 4326, always_xy=True).transform(*en_33n)
case("utm", "utm_inverse matches PROJ in zone 33 near 78 N", [
    f"let xy: Vec<f64> = {lit(np.stack(en_33n, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll_33n, 1), 'f64')}",
    "utm.utm_inverse(33, false, mut xy)?",
    *close("xy", "want", "1e-9")])

ll_33s = [(10.0, -75.0), (15.0, -75.0), (20.0, -75.0)]
en_33s = pyproj.Transformer.from_crs(4326, 32733, always_xy=True).transform(*zip(*ll_33s))
case("utm", "utm_forward south matches PROJ in zone 33 near 75 S", [
    f"let xy: Vec<f64> = {lit(ll_33s, 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(en_33s, 1), 'f64')}",
    "utm.utm_forward(33, true, mut xy)?",
    *close("xy", "want", "1e-6")])

inv_ll_33s = pyproj.Transformer.from_crs(32733, 4326, always_xy=True).transform(*en_33s)
case("utm", "utm_inverse south matches PROJ in zone 33 near 75 S", [
    f"let xy: Vec<f64> = {lit(np.stack(en_33s, 1), 'f64')}",
    f"let want: Vec<f64> = {lit(np.stack(inv_ll_33s, 1), 'f64')}",
    "utm.utm_inverse(33, true, mut xy)?",
    *close("xy", "want", "1e-9")])

# PROJ has no exception-aware UTM zone lookup, so zone_for boundary and Norway/Svalbard
# cases are hand-worked in pkg/utm/utm_tests.blood rather than recorded here.
for title, dtype, extra in (("float32 strips", np.float32, {}), ("uint16 tiles", np.uint16, {"tile": (16, 16)})):
    a = np.round(rng.random((5, 6)) * 900).astype(dtype)
    f = io.BytesIO()
    tifffile.imwrite(f, a, photometric="minisblack", metadata=None, software=False, extratags=[
        (33550, 12, 3, (30.0, 30.0, 0.0), True), (33922, 12, 6, (0.0, 0.0, 0.0, -91.5, 32.5, 0.0), True)], **extra)
    case("geotiff", f"reads {title} as tifffile wrote them", [
        f"let file: Vec<u8> = {lit(np.frombuffer(f.getvalue(), np.uint8), 'u8')}",
        f"let want: Vec<f32> = {lit(a, 'f32')}",
        "let t = geotiff.Tiff.open(file)?",
        "let out: Vec<f32> = Vec.filled(30, 0.0f32)",
        "t.read(file, 0.0, mut out)?",
        "assert out == want",
        "geotiff.tests.check_truncations(file)",
        "geotiff.tests.check_byte_flips(file)"])

sparse = np.round(rng.random((32, 32)) * 900).astype(np.float32)
missing = {1, 2}


def sparse_tiles():
    for r in range(0, 32, 16):
        for c in range(0, 32, 16):
            if (r // 16) * 2 + c // 16 in missing:
                yield None
            else:
                yield sparse[r : r + 16, c : c + 16]


f = io.BytesIO()
tifffile.imwrite(f, sparse_tiles(), shape=sparse.shape, dtype=sparse.dtype,
    photometric="minisblack", metadata=None, software=False, tile=(16, 16), extratags=[
        (33550, 12, 3, (30.0, 30.0, 0.0), True), (33922, 12, 6, (0.0, 0.0, 0.0, -91.5, 32.5, 0.0), True),
        (42113, 2, 3, "-9999", True)])
raw = f.getvalue()
with tifffile.TiffFile(io.BytesIO(raw)) as tf:
    want = tf.pages[0].asarray()
case("geotiff", "fills sparse float32 tiles with NoData as tifffile wrote them", [
    f"let file: Vec<u8> = {lit(np.frombuffer(raw, np.uint8), 'u8')}",
    f"let want: Vec<f32> = {lit(want, 'f32')}",
    "let t = geotiff.Tiff.open(file)?",
    "let out: Vec<f32> = Vec.filled(1024, 0.0f32)",
    "t.read(file, -9999.0, mut out)?",
    "assert out == want",
    "geotiff.tests.check_truncations(file)",
    "geotiff.tests.check_byte_flips(file)"])


def matrix_reference_case(title, byteorder, matrix):
    pixels = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    f = io.BytesIO()
    tifffile.imwrite(f, pixels, photometric="minisblack", metadata=None, software=False,
        byteorder=byteorder, extratags=[(34264, 12, 16, matrix, True)])
    raw = f.getvalue()
    with tifffile.TiffFile(io.BytesIO(raw)) as tf:
        m = tf.pages[0].tags[34264].value
    west, north, scale_x, scale_y = m[3], m[7], m[0], -m[5]
    case("geotiff", title, [
        f"let file: Vec<u8> = {lit(np.frombuffer(raw, np.uint8), 'u8')}",
        f"let want: Vec<f32> = {lit(pixels, 'f32')}",
        "let t = geotiff.Tiff.open(file)?",
        "assert t.position == geotiff.Position.NorthUp",
        f"assert (t.west - ({float(west)!r})).abs() <= 1e-12",
        f"assert (t.north - ({float(north)!r})).abs() <= 1e-12",
        f"assert (t.scale_x - ({float(scale_x)!r})).abs() <= 1e-12",
        f"assert (t.scale_y - ({float(scale_y)!r})).abs() <= 1e-12",
        "let out: Vec<f32> = Vec.filled(6, 0.0f32)",
        "t.read(file, 0.0, mut out)?",
        "assert out == want",
        "geotiff.tests.check_truncations(file)",
        "geotiff.tests.check_byte_flips(file)"])


def tiepoint_reference_case(title, byteorder, scale, tie):
    pixels = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    f = io.BytesIO()
    tifffile.imwrite(f, pixels, photometric="minisblack", metadata=None, software=False,
        byteorder=byteorder, extratags=[(33550, 12, 3, scale, True), (33922, 12, 6, tie, True)])
    raw = f.getvalue()
    with tifffile.TiffFile(io.BytesIO(raw)) as tf:
        s = tf.pages[0].tags[33550].value
        tp = tf.pages[0].tags[33922].value
    west = tp[3] - tp[0] * s[0]
    north = tp[4] + tp[1] * s[1]
    case("geotiff", title, [
        f"let file: Vec<u8> = {lit(np.frombuffer(raw, np.uint8), 'u8')}",
        f"let want: Vec<f32> = {lit(pixels, 'f32')}",
        "let t = geotiff.Tiff.open(file)?",
        "assert t.position == geotiff.Position.NorthUp",
        f"assert (t.west - ({float(west)!r})).abs() <= 1e-12",
        f"assert (t.north - ({float(north)!r})).abs() <= 1e-12",
        f"assert (t.scale_x - ({float(s[0])!r})).abs() <= 1e-12",
        f"assert (t.scale_y - ({float(s[1])!r})).abs() <= 1e-12",
        "let out: Vec<f32> = Vec.filled(6, 0.0f32)",
        "t.read(file, 0.0, mut out)?",
        "assert out == want",
        "geotiff.tests.check_truncations(file)",
        "geotiff.tests.check_byte_flips(file)"])


for title, byteorder in [("reads a north-up ModelTransformation as tifffile wrote it", "<"),
                         ("reads a north-up ModelTransformation in big-endian byte order", ">")]:
    matrix_reference_case(title, byteorder,
        (30.0, 0.0, 0.0, -91.5, 0.0, -20.0, 0.0, 32.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
for title, byteorder in [("applies a nonzero tiepoint as tifffile wrote it", "<"),
                         ("applies a nonzero tiepoint in big-endian byte order", ">")]:
    tiepoint_reference_case(title, byteorder, (30.0, 20.0, 0.0), (2.0, 3.0, 0.0, -91.5, 32.5, 0.0))


def pixel_reference_case(title, pixels):
    f = io.BytesIO()
    tifffile.imwrite(f, pixels, photometric="minisblack", metadata=None, software=False)
    raw = f.getvalue()
    with tifffile.TiffFile(io.BytesIO(raw)) as tf:
        want = tf.pages[0].asarray()
    case("geotiff", title, [
        f"let file: Vec<u8> = {lit(np.frombuffer(raw, np.uint8), 'u8')}",
        f"let want: Vec<f32> = {lit(want.astype(np.float32), 'f32')}",
        "let t = geotiff.Tiff.open(file)?",
        f"let out: Vec<f32> = Vec.filled({want.size}, 0.0f32)",
        "t.read(file, 0.0, mut out)?",
        "assert out == want",
        "geotiff.tests.check_truncations(file)",
        "geotiff.tests.check_byte_flips(file)"])


def rejection_reference_case(title, pixels, error, **options):
    f = io.BytesIO()
    tifffile.imwrite(f, pixels, photometric="minisblack", metadata=None, software=False, **options)
    case("geotiff", title, [
        f"let file: Vec<u8> = {lit(np.frombuffer(f.getvalue(), np.uint8), 'u8')}",
        "match try { geotiff.Tiff.open(file)? } {",
        "    .Ok(_) => assert false,",
        f"    .Err(e) => assert e == geotiff.BadTiff.{error},",
        "}",
        "match try { geotiff.Tiff.open_prefix(file)? } {",
        "    .Ok(_) => assert false,",
        f"    .Err(e) => assert e == geotiff.BadTiff.{error},",
        "}"])


pixel_reference_case("reads signed 8-bit samples as tifffile wrote them",
    np.array([[-1, -128, 5], [127, 0, -2]], dtype=np.int8))
for name, values, dtype in [
    ("uint32", [[1, 1000000, 4294967295]], np.uint32),
    ("int32", [[-1, 7, -2147483648]], np.int32),
    ("float16", [[1.0, -2.5, 0.0]], np.float16),
]:
    rejection_reference_case(f"refuses {name} samples as tifffile wrote them",
        np.array(values, dtype=dtype), "UnsupportedFormat")
rejection_reference_case("refuses two contiguous samples per pixel as tifffile wrote them",
    np.array([[[1, 2], [3, 4], [5, 6]]], dtype=np.uint8), "UnsupportedSamples",
    planarconfig="contig", extrasamples=["unassalpha"])
rejection_reference_case("refuses two planar samples per pixel as tifffile wrote them",
    np.array([[[1, 3, 5]], [[2, 4, 6]]], dtype=np.uint8), "UnsupportedSamples",
    planarconfig="separate", extrasamples=["unassalpha"])


def gaussian_record(title, z, r, c, sy, sx, mode, border):
    smooth = ndimage.gaussian_filter(z, sigma=(sy, sx), mode=mode)
    case("raster", title, [
        f"let z: Vec<f64> = {lit(z, 'f64')}",
        f"let want: Vec<f64> = {lit(smooth, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({r * c}, 0.0f64)",
        f"raster.gaussian_filter(z, {r}, {c}, {sy!r}, {sx!r}, raster.Border.{border}, mut out)?",
        *close("out", "want", "1e-9")])


for title, (r, c), (sy, sx) in [
    ("gaussian_filter matches scipy on 6x8 with sigma 1.3 by 2.2", (6, 8), (1.3, 2.2)),
    ("gaussian_filter matches scipy with a zero sigma axis", (5, 7), (0.0, 1.7)),
]:
    z = np.round(rng.normal(size=(r, c)) * 100.0, 3)
    gaussian_record(title, z, r, c, sy, sx, "nearest", "Nearest")
    gaussian_record(f"{title}, mode reflect", z, r, c, sy, sx, "reflect", "Reflect")

wrng = np.random.default_rng(20261225)
wide = np.round(wrng.normal(size=(2, 3)) * 100.0, 3)
for mode, border in [("nearest", "Nearest"), ("reflect", "Reflect")]:
    gaussian_record(
        f"gaussian_filter matches scipy with a kernel wider than the 2x3 grid, mode {mode}",
        wide, 2, 3, 1.0, 1.6, mode, border)
for title, (r, c), (sy, sx) in [
    ("gaussian_filter matches scipy on a one-row grid, mode reflect", (1, 7), (1.2, 2.5)),
    ("gaussian_filter matches scipy on a one-column grid, mode reflect", (7, 1), (2.5, 1.2)),
]:
    z = np.round(wrng.normal(size=(r, c)) * 100.0, 3)
    gaussian_record(title, z, r, c, sy, sx, "reflect", "Reflect")

# 9x11 with sigma=(0.6, 0.8) has rad=(2, 3), so rows > 2*rad_y and cols > 2*rad_x:
# both axes exercise the interior fast path and its seam with the border loops.
interior = np.round(wrng.normal(size=(9, 11)) * 100.0, 3)
for mode, border in [("nearest", "Nearest"), ("reflect", "Reflect")]:
    gaussian_record(
        f"gaussian_filter matches scipy on 9x11 with sigma 0.6 by 0.8 and interior cells, mode {mode}",
        interior, 9, 11, 0.6, 0.8, mode, border)

br, bc = 5, 7
bz = np.round(rng.normal(size=(br, bc)) * 50.0, 2)
positions = [(0.0, 0.0), (0.5, 0.5), (1.25, 3.5), (3.9, 6.0), (4.0, 6.0),
             (2.0, 1.0), (-0.5, 1.0), (4.2, 3.0), (2.0, 6.5), (-1.0, -1.0)]
for _ in range(6):
    positions.append((float(rng.random() * (br - 1)), float(rng.random() * (bc - 1))))
rs = np.array([p[0] for p in positions], dtype=np.float64)
cs = np.array([p[1] for p in positions], dtype=np.float64)
bsample = ndimage.map_coordinates(bz, [rs, cs], order=1)
case("raster", "bilinear matches scipy map_coordinates order=1", [
    f"let z: Vec<f64> = {lit(bz, 'f64')}",
    f"let rs: Vec<f64> = {lit(rs, 'f64')}",
    f"let cs: Vec<f64> = {lit(cs, 'f64')}",
    f"let want: Vec<f64> = {lit(bsample, 'f64')}",
    "for i in 0..want.len() {",
    f"    let got = raster.bilinear(z, {br}, {bc}, rs[i], cs[i])?",
    "    assert (got - want[i]).abs() <= 1e-9",
    "}"])


def bilinear_ieee_case(title, grid, positions):
    grid = np.asarray(grid, dtype=np.float64)
    r, c = grid.shape
    ps = np.asarray(positions, dtype=np.float64)
    rows_at = ps[:, 0]
    cols_at = ps[:, 1]
    want = ndimage.map_coordinates(grid, [rows_at, cols_at], order=1)
    case("raster", title, [
        f"let z: Vec<f64> = {lit(grid, 'f64')}",
        f"let rs: Vec<f64> = {lit(rows_at, 'f64')}",
        f"let cs: Vec<f64> = {lit(cols_at, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        "for i in 0..want.len() {",
        f"    let got = raster.bilinear(z, {r}, {c}, rs[i], cs[i])?",
        "    let w = want[i]",
        "    if w.is_nan() {",
        "        assert got.is_nan()",
        "    } else if got != w {",
        "        assert (got - w).abs() <= 1e-9",
        "    }",
        "}"])
    return want


want = bilinear_ieee_case(
    "bilinear propagates NaN and Inf at the last row and column like scipy",
    [[1.0, 2.0, np.nan, 4.0], [5.0, 6.0, 7.0, np.inf], [9.0, np.inf, 11.0, 12.0]],
    [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.0, 3.0), (2.0, 0.0), (2.0, 1.0),
     (2.0, 3.0), (1.5, 2.5), (0.0, 2.0), (2.5, 1.0), (0.25, 2.75)])
assert np.isnan(want).any() and np.isposinf(want).any() and np.isfinite(want).any()
bilinear_ieee_case(
    "bilinear propagates Inf on a 1x1 grid like scipy",
    [[np.inf]],
    [(0.0, 0.0)])
bilinear_ieee_case(
    "bilinear propagates Inf on a 1x2 grid like scipy",
    [[1.0, np.inf]],
    [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)])
bilinear_ieee_case(
    "bilinear propagates Inf on a 2x1 grid like scipy",
    [[1.0], [np.inf]],
    [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)])

pct_qs = np.array([0.0, 1.0, 12.5, 25.0, 33.3, 50.0, 66.7, 75.0, 90.0, 100.0], dtype=np.float64)
for title, values in [
    ("percentile matches numpy with linear interpolation", np.round(rng.normal(size=37) * 100.0, 3)),
    ("percentiles match numpy on a short sample", np.array([4.0, -1.0, 4.0, 10.5], dtype=np.float64)),
]:
    want = np.percentile(values, pct_qs)
    case("raster", title, [
        f"let values: Vec<f64> = {lit(values, 'f64')}",
        f"let qs: Vec<f64> = {lit(pct_qs, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({pct_qs.size}, 0.0f64)",
        "raster.percentiles(values, qs, mut out)?",
        "for i in 0..want.len() { assert (out[i] - want[i]).abs() <= 1e-12 }",
        "for i in 0..want.len() {",
        "    let got = raster.percentile(values, qs[i])?",
        "    assert (got - want[i]).abs() <= 1e-12",
        "}"])

nan_values = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float64)
assert np.isnan(np.percentile(nan_values, pct_qs)).all()
case("raster", "percentiles propagate NaN like numpy.percentile", [
    f"let values: Vec<f64> = {lit(nan_values, 'f64')}",
    f"let qs: Vec<f64> = {lit(pct_qs, 'f64')}",
    f"let out: Vec<f64> = Vec.filled({pct_qs.size}, 0.0f64)",
    "raster.percentiles(values, qs, mut out)?",
    "for i in 0..out.len() { assert out[i].is_nan() }",
    "for i in 0..qs.len() {",
    "    let got = raster.percentile(values, qs[i])?",
    "    assert got.is_nan()",
    "}"])

grng = np.random.default_rng(20261224)


def random_ring(cx, cy, rx, ry, n, wobble, phase=0.0):
    pts = []
    for i in range(n):
        angle = phase + (i + (grng.random() - 0.5) * 0.6) * (2.0 * np.pi / n)
        scale = 1.0 - wobble + 2.0 * wobble * grng.random()
        pts.append((round(float(cx + rx * scale * np.cos(angle)), 4),
                    round(float(cy + ry * scale * np.sin(angle)), 4)))
    pts.append(pts[0])
    return pts


def geojson_polygon(cx, cy, rx, ry, n, wobble, phase=0.0, holes=()):
    shell = random_ring(cx, cy, rx, ry, n, wobble, phase)
    interiors = [random_ring(*hole) for hole in holes]
    poly = Polygon(shell, interiors)
    assert poly.is_valid
    return poly


def geojson_record(title, geom, west, south, east, north, rows, cols):
    xs = west + (np.arange(cols) + 0.5) * (east - west) / cols
    ys = north - (np.arange(rows) + 0.5) * (north - south) / rows
    xx, yy = np.meshgrid(xs, ys)
    mask = shapely.contains_xy(geom, xx.ravel(), yy.ravel()).astype(np.uint8)
    src = json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": mapping(geom),
        }],
    }, separators=(",", ":"))
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    verts = sum(len(poly.exterior.coords) + sum(len(r.coords) for r in poly.interiors) for poly in polys)
    case("geojson", title, [
        f'let src = r#"{src}"#',
        f"let g = geojson.Grid {{ west: {west!r}, south: {south!r}, east: {east!r}, north: {north!r}, rows: {rows}, cols: {cols} }}",
        f"let out: Vec<u8> = Vec.filled({rows * cols}, 0u8)",
        f"let want: Vec<u8> = {lit(mask, 'u8')}",
        f"assert geojson.geojson_mask(src, g, mut out)? == {verts}",
        "assert out == want",
    ])


poly = geojson_polygon(0.0, 0.0, 3.3, 2.9, 11, 0.15, 0.1, holes=[
    (-1.3, 0.7, 0.85, 0.7, 6, 0.12, 0.3),
    (1.2, -0.8, 0.8, 0.75, 6, 0.12, 0.7),
])
assert len(poly.interiors) == 2
geojson_record("geojson mask matches shapely on a random polygon with two holes", poly, -4.0, -3.5, 4.0, 3.5, 7, 8)

poly = geojson_polygon(-0.2, 0.1, 3.5, 3.1, 12, 0.18, 0.6, holes=[
    (0.5, -0.3, 1.1, 0.9, 7, 0.12, 0.2),
])
geojson_record("geojson mask matches shapely on a random polygon with a hole", poly, -4.0, -4.0, 4.0, 4.0, 8, 8)

a = geojson_polygon(-2.1, 0.2, 1.6, 1.4, 7, 0.16, 0.2)
b = geojson_polygon(2.0, -0.3, 1.5, 1.7, 8, 0.16, 0.5)
assert a.disjoint(b)
multi = MultiPolygon([a, b])
geojson_record("geojson mask matches shapely on a random MultiPolygon", multi, -4.0, -4.0, 4.0, 4.0, 8, 8)

a = geojson_polygon(-2.2, 0.0, 1.7, 1.5, 8, 0.15, 0.3, holes=[
    (-2.2, 0.0, 0.55, 0.5, 6, 0.1, 0.4),
])
b = geojson_polygon(2.3, 0.4, 1.4, 1.6, 7, 0.17, 0.8)
assert a.disjoint(b)
multi = MultiPolygon([a, b])
geojson_record("geojson mask matches shapely on a random MultiPolygon with a hole", multi, -4.0, -4.0, 4.0, 4.0, 8, 8)

poly = geojson_polygon(0.0, -0.5, 4.0, 3.5, 10, 0.18, 0.6)
assert 0 < shapely.contains_xy(poly, *np.meshgrid(
    -2.0 + (np.arange(7) + 0.5) * 5.0 / 7,
    2.5 - (np.arange(6) + 0.5) * 4.5 / 6,
)).sum() < 42
geojson_record("geojson mask matches shapely on a polygon partly outside the grid", poly, -2.0, -2.0, 3.0, 2.5, 6, 7)

poly = geojson_polygon(2.7, 2.4, 3.0, 2.6, 9, 0.17, 0.15)
assert 0 < shapely.contains_xy(poly, *np.meshgrid(
    -1.0 + (np.arange(5) + 0.5) * 4.0 / 5,
    3.0 - (np.arange(5) + 0.5) * 4.0 / 5,
)).sum() < 25
geojson_record("geojson mask matches shapely on a polygon partly outside a corner", poly, -1.0, -1.0, 3.0, 3.0, 5, 5)

poly = Polygon([(0.0, 0.0), (0.2, 1.4), (0.2, 0.0), (0.0, 0.0)])
geojson_record("geojson mask matches shapely on a decimal-aligned slanted edge", poly, 0.0, 0.0, 1.0, 1.0, 5, 5)

poly = Polygon([(0.2, 0.2), (7.2, 0.2), (0.2, 7.2), (0.2, 0.2)])
geojson_record("geojson mask matches shapely on a decimal-aligned slanted triangle", poly, -0.3, -0.3, 7.7, 7.7, 8, 8)

mrng = np.random.default_rng(20261224)
bmask = (mrng.random((6, 8)) < 0.34).astype(np.uint8)
for scipy_name, blood_name, conn, it in [
    ("binary_dilation", "dilate", 4, 1),
    ("binary_dilation", "dilate", 8, 2),
    ("binary_erosion", "erode", 4, 2),
    ("binary_erosion", "erode", 8, 1),
    ("binary_opening", "open", 4, 1),
    ("binary_opening", "open", 8, 2),
    ("binary_closing", "close", 4, 1),
    ("binary_closing", "close", 8, 2),
]:
    structure = np.ones((3, 3), bool) if conn == 8 else None
    want = getattr(ndimage, scipy_name)(bmask, structure=structure, iterations=it).astype(np.uint8)
    case("morphology", f"{blood_name} {conn}-connected iterations {it} matches scipy", [
        f"let mask: Vec<u8> = {lit(bmask, 'u8')}",
        f"let want: Vec<u8> = {lit(want, 'u8')}",
        f"let out: Vec<u8> = Vec.filled({bmask.size}, 0u8)",
        f"morphology.{blood_name}(mask, 6, 8, {conn}, {it}, mut out)?",
        "assert out == want"])

dmask = np.zeros((8, 8), np.uint8)
dmask[1:7, 1:7] = 1
dmask[1, 1] = 0
for scipy_name, blood_name in [("binary_erosion", "erode"), ("binary_opening", "open")]:
    for conn in [4, 8]:
        structure = np.ones((3, 3), bool) if conn == 8 else None
        for it in [1, 2]:
            want = getattr(ndimage, scipy_name)(dmask, structure=structure, iterations=it).astype(np.uint8)
            case("morphology", f"{blood_name} {conn}-connected iterations {it} matches scipy on a dense mask", [
                f"let mask: Vec<u8> = {lit(dmask, 'u8')}",
                f"let want: Vec<u8> = {lit(want, 'u8')}",
                f"let out: Vec<u8> = Vec.filled({dmask.size}, 0u8)",
                f"morphology.{blood_name}(mask, 8, 8, {conn}, {it}, mut out)?",
                "assert out == want"])

hmask = (mrng.random((7, 9)) < 0.52).astype(np.uint8)
hwant = ndimage.binary_fill_holes(hmask).astype(np.uint8)
case("morphology", "fill_holes matches scipy on a random mask", [
    f"let mask: Vec<u8> = {lit(hmask, 'u8')}",
    f"let want: Vec<u8> = {lit(hwant, 'u8')}",
    f"let out: Vec<u8> = Vec.filled({hmask.size}, 0u8)",
    "morphology.fill_holes(mask, 7, 9, mut out)?",
    "assert out == want"])

diag = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 0, 0, 1],
                 [1, 0, 0, 0, 1], [1, 1, 1, 1, 0]], np.uint8)
diag_want = ndimage.binary_fill_holes(diag).astype(np.uint8)
case("morphology", "fill_holes fills a hole touching the border only diagonally", [
    f"let mask: Vec<u8> = {lit(diag, 'u8')}",
    f"let want: Vec<u8> = {lit(diag_want, 'u8')}",
    f"let out: Vec<u8> = Vec.filled({diag.size}, 0u8)",
    "morphology.fill_holes(mask, 5, 5, mut out)?",
    "assert out == want"])

z = np.round(mrng.normal(size=(5, 7)) * 20.0, 3)
for scipy_name, blood_name, size in [
    ("minimum_filter", "minimum_filter", (3, 4)),
    ("maximum_filter", "maximum_filter", (4, 3)),
    ("grey_opening", "grey_opening", (2, 4)),
]:
    want = getattr(ndimage, scipy_name)(z, size=size, mode="nearest")
    case("morphology", f"{blood_name} matches scipy with rectangular window {size[0]}x{size[1]} and mode nearest", [
        f"let z: Vec<f64> = {lit(z, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({z.size}, 0.0f64)",
        f"morphology.{blood_name}(z, 5, 7, {size[0]}, {size[1]}, mut out)?",
        "assert out == want"])

small = np.round(mrng.normal(size=(3, 4)) * 15.0, 3)
for scipy_name, blood_name, size in [
    ("minimum_filter", "minimum_filter", (7, 9)),
    ("maximum_filter", "maximum_filter", (6, 8)),
    ("grey_opening", "grey_opening", (4, 2)),
    ("grey_opening", "grey_opening", (5, 7)),
]:
    want = getattr(ndimage, scipy_name)(small, size=size, mode="nearest")
    case("morphology", f"{blood_name} matches scipy with window {size[0]}x{size[1]} larger than the 3x4 grid", [
        f"let z: Vec<f64> = {lit(small, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({small.size}, 0.0f64)",
        f"morphology.{blood_name}(z, 3, 4, {size[0]}, {size[1]}, mut out)?",
        "assert out == want"])

nz = np.round(mrng.normal(size=(4, 5)) * 10.0, 3)
nz[0, 1] = np.nan
nz[2, 3] = np.nan
for scipy_name, blood_name, size in [
    ("minimum_filter", "minimum_filter", (2, 3)),
    ("maximum_filter", "maximum_filter", (3, 2)),
    ("grey_opening", "grey_opening", (2, 2)),
]:
    want = getattr(ndimage, scipy_name)(nz, size=size, mode="nearest")
    case("morphology", f"{blood_name} matches scipy with NaN and mode nearest", [
        f"let z: Vec<f64> = {lit(nz, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({nz.size}, 0.0f64)",
        f"morphology.{blood_name}(z, 4, 5, {size[0]}, {size[1]}, mut out)?",
        "for i in 0..want.len() {",
        "    if want[i].is_nan() { assert out[i].is_nan() } else { assert out[i] == want[i] }",
        "}"])

def skeleton_case(title, mask):
    mask = np.asarray(mask, np.uint8)
    r, c = mask.shape
    want = skeletonize(mask).astype(np.uint8)
    case("skeleton", f"skeletonize matches skimage, {title}", [
        f"let mask: Vec<u8> = {lit(mask, 'u8')}",
        f"let want: Vec<u8> = {lit(want, 'u8')}",
        f"let out: Vec<u8> = Vec.filled({r * c}, 0u8)",
        f"skeleton.skeletonize(mask, {r}, {c}, mut out)?",
        "assert out == want"])

thick = np.zeros((11, 13), np.uint8)
thick[1:4, 1:12] = 1
thick[5:10, 1:4] = 1
rr, cc = np.ogrid[0:11, 0:13]
thick[(rr >= 5) & (cc >= 5) & (np.abs((rr - 5) - (cc - 5)) <= 1)] = 1
skeleton_case("thick lines", thick)

junc = np.zeros((12, 14), np.uint8)
junc[1:11, 5:8] = 1
junc[4:7, 1:13] = 1
rr, cc = np.ogrid[0:12, 0:14]
junc[(rr >= 7) & (cc >= 8) & (np.abs((rr - 7) - (cc - 8)) <= 1)] = 1
skeleton_case("junctions", junc)

ring = np.zeros((15, 17), np.uint8)
ring[1:8, 1:8] = 1
ring[3:6, 3:6] = 0
rr, cc = np.ogrid[0:15, 0:17]
d2 = (rr - 9.5) ** 2 + (cc - 11.5) ** 2
ring[(d2 <= 12.0) & (d2 >= 4.0)] = 1
skeleton_case("rings", ring)

blob = np.zeros((11, 13), np.uint8)
blob[0:4, 1:5] = 1
blob[4:8, 0:3] = 1
blob[7:11, 8:12] = 1
blob[2:6, 10:13] = 1
skeleton_case("blobs touching the grid edge", blob)

srng = np.random.default_rng(20261224)
for title, shape, density in (("random mask 1", (9, 11), 0.55),
                              ("random mask 2", (12, 8), 0.4),
                              ("random mask 3", (10, 10), 0.7)):
    skeleton_case(title, (srng.random(shape) < density).astype(np.uint8))

# Vector cases use their own RNG so the earlier packages' recorded values do not move.
vrng = np.random.default_rng(20261224)


def flat(pts):
    return [float(v) for p in pts for v in p]


def record_nearest(title, px, py, lines):
    coords = flat([p for line in lines for p in line])
    starts = []
    total = 0
    for line in lines:
        starts.append(total)
        total += len(line)
    point = Point(px, py)
    best_i, best_d = 0, float("inf")
    for i, line in enumerate(lines):
        d = LineString(line).distance(point)
        if d < best_d:
            best_i, best_d = i, d
    near = nearest_points(point, LineString(lines[best_i]))[1]
    case("vector", title, [
        f"let coords: Vec<f64> = {lit(coords, 'f64')}",
        f"let starts: Vec<u64> = {lit(starts, 'u64')}",
        "let out: Vec<f64> = Vec.filled(2, 0.0f64)",
        f"let hit = vector.nearest_line({float(px)!r}, {float(py)!r}, coords, starts, mut out)?",
        f"assert hit.1 == {best_i}u64",
        f"assert (hit.0 - {best_d!r}).abs() <= 1e-9",
        f"assert (out[0] - {near.x!r}).abs() <= 1e-9",
        f"assert (out[1] - {near.y!r}).abs() <= 1e-9",
    ])


def random_lines(count, seed):
    r = np.random.default_rng(seed)
    lines = []
    for _ in range(count):
        n = int(r.integers(2, 6))
        lines.append([(round(float(x), 3), round(float(y), 3)) for x, y in r.uniform(0, 100, (n, 2))])
    return lines


record_nearest("nearest_line matches Shapely on polylines", 43.25, 61.5, random_lines(4, 101))
record_nearest("nearest_line matches Shapely on segments and zero-length lines", 5.0, 5.0, [
    [(20.0, 10.0), (30.0, 15.0)],
    [(14.0, 8.0), (14.0, 8.0)],
    [(0.0, 9.0), (12.0, 9.0), (12.0, 2.0)],
])
record_nearest("nearest_line matches Shapely for a point on a line", 12.0, 4.0, [
    [(0.0, 0.0), (12.0, 0.0), (12.0, 10.0)],
    [(30.0, 0.0), (30.0, 10.0)],
])


def record_simplify(title, coords, tol):
    line = LineString(coords)
    simp = line.simplify(tol, preserve_topology=False)
    want = flat(simp.coords)
    src = flat(coords)
    case("vector", title, [
        f"let line: Vec<f64> = {lit(src, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({len(src)}, 0.0f64)",
        f"let n = vector.simplify(line, {float(tol)!r}, mut out)?",
        f"assert n == {len(simp.coords)}u64",
        "for i in 0..want.len() { assert (out[i] - want[i]).abs() <= 1e-12 }",
    ])


walk = [(0.0, 0.0)]
for _ in range(17):
    x, y = walk[-1]
    walk.append((round(x + float(vrng.uniform(-1.5, 3.0)), 3), round(y + float(vrng.uniform(-2.0, 2.0)), 3)))
record_simplify("simplify matches Shapely Douglas-Peucker at tolerance 0.75", walk, 0.75)
record_simplify("simplify matches Shapely Douglas-Peucker at tolerance 2.5", walk, 2.5)
record_simplify("simplify matches Shapely Douglas-Peucker at tolerance 0", walk, 0.0)
record_simplify("simplify matches Shapely on repeated and collinear points",
                [(0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (2.0, 2.0), (4.0, 4.0)], 0.25)
record_simplify("simplify matches Shapely when every point repeats",
                [(3.5, -2.25), (3.5, -2.25), (3.5, -2.25), (3.5, -2.25)], 0.5)
record_simplify("simplify matches Shapely on exactly collinear points at tolerance 0",
                [(0.0, 0.0), (0.0, 6.0), (0.0, 42.0), (0.0, 147.0)], 0.0)
record_simplify("simplify matches Shapely on a point exactly at the tolerance",
                [(5.0, 2.0), (0.0, 2.0), (1.0, 5.0)], 3.0)
record_simplify("simplify matches Shapely on an integer lattice line",
                [(4.0, 4.0), (4.0, 0.0), (4.0, 4.0), (0.0, 5.0), (2.0, 2.0), (3.0, 4.0), (2.0, 3.0), (1.0, 3.0),
                 (3.0, 5.0), (2.0, 1.0), (3.0, 4.0), (5.0, 1.0), (5.0, 2.0), (4.0, 1.0), (1.0, 3.0)], 2.0)


def canonical_mrr(geom):
    if geom.geom_type == "Point":
        return [float(geom.x), float(geom.y)], 1
    if geom.geom_type == "LineString":
        pts = sorted((float(x), float(y)) for x, y in geom.coords)
        a, b = pts[0], pts[-1]
        return [a[0], a[1], b[0], b[1]], 2
    if geom.geom_type == "Polygon":
        ring = [(float(x), float(y)) for x, y in geom.exterior.coords[:-1]]
        n = len(ring)
        area2 = sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
        if area2 < 0:
            ring.reverse()
        start = min(range(len(ring)), key=lambda i: (ring[i][0], ring[i][1]))
        ring = ring[start:] + ring[:start]
        return [v for p in ring for v in p], len(ring)
    raise ValueError(f"unexpected minimum_rotated_rectangle type {geom.geom_type}")


def record_mrr(title, pts):
    geom = MultiPoint(pts).minimum_rotated_rectangle
    want, n_want = canonical_mrr(geom)
    src = flat(pts)
    case("vector", title, [
        f"let pts: Vec<f64> = {lit(src, 'f64')}",
        f"let want: Vec<f64> = {lit(want, 'f64')}",
        "let out: Vec<f64> = Vec.filled(8, 0.0f64)",
        f"assert vector.min_rotated_rect(pts, mut out)? == {n_want}u64",
        "for i in 0..want.len() { assert (out[i] - want[i]).abs() <= 1e-9 }",
    ])


vmrng = np.random.default_rng(20261225)
random_pts = [(round(float(x), 3), round(float(y), 3)) for x, y in vmrng.uniform(0, 100, (12, 2))]
record_mrr("min_rotated_rect matches Shapely on scattered points", random_pts)
record_mrr("min_rotated_rect matches Shapely with repeated points",
           random_pts + random_pts[:4] + [random_pts[3]])
record_mrr("min_rotated_rect matches Shapely on one repeated point",
           [(3.5, -2.25), (3.5, -2.25), (3.5, -2.25), (3.5, -2.25)])
record_mrr("min_rotated_rect matches Shapely on two points", [(7.0, -1.5), (2.0, 4.5)])
record_mrr("min_rotated_rect matches Shapely on collinear points",
           [(-4.0, 6.0), (-2.0, 9.0), (0.0, 12.0), (3.0, 16.5), (6.0, 21.0)])
record_mrr("min_rotated_rect matches Shapely on an axis-aligned square",
           [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

# Polygon cases use their own RNG and explicit probes so earlier packages do not move.
prng = np.random.default_rng(20261226)


def flat_points(pts):
    return [float(v) for p in pts for v in p]


def polygon_input(polys, open_rings=False):
    coords = []
    rings = []
    poly_starts = []
    for poly in polys:
        poly_starts.append(len(rings))
        for ring in [poly.exterior, *poly.interiors]:
            pts = [(float(x), float(y)) for x, y in ring.coords]
            if open_rings and len(pts) > 1 and pts[-1] == pts[0]:
                pts = pts[:-1]
            rings.append(len(coords) // 2)
            coords.extend(flat_points(pts))
    return coords, rings, poly_starts


def shapely_place(polys, x, y):
    pt = Point(float(x), float(y))
    for i, poly in enumerate(polys):
        if poly.contains(pt):
            return 2, i
    for i, poly in enumerate(polys):
        if poly.covers(pt):
            return 1, i
    return 0, 0


def ring_probes(ring):
    pts = [(float(x), float(y)) for x, y in ring.coords]
    out = []
    for a, b in zip(pts, pts[1:]):
        out.append(a)
        out.append(((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))
    return out


def record_locate(title, polys, points, open_rings=False):
    for poly in polys:
        assert poly.is_valid, title
    coords, rings, poly_starts = polygon_input(polys, open_rings)
    want_place = []
    want_poly = []
    counts = [0, 0, 0]
    for x, y in points:
        place, idx = shapely_place(polys, x, y)
        want_place.append(place)
        want_poly.append(idx)
        counts[place] += 1
    assert counts[0] > 0 and counts[1] > 0 and counts[2] > 0, (title, counts)
    case("polygon", title, [
        f"let coords: Vec<f64> = {lit(coords, 'f64')}",
        f"let rings: Vec<u64> = {lit(rings, 'u64')}",
        f"let polygons: Vec<u64> = {lit(poly_starts, 'u64')}",
        f"let points: Vec<f64> = {lit(flat_points(points), 'f64')}",
        f"let want_place: Vec<u8> = {lit(want_place, 'u8')}",
        f"let want_poly: Vec<u64> = {lit(want_poly, 'u64')}",
        "let ps = polygon.Polygons.build(coords, rings, polygons)?",
        "for i in 0..want_place.len() {",
        "    let got = ps.locate(points[i * 2], points[i * 2 + 1])",
        "    match got {",
        "        polygon.Place.Outside => assert want_place[i] == 0u8,",
        "        polygon.Place.Edge(index) => {",
        "            assert want_place[i] == 1u8",
        "            assert index == want_poly[i]",
        "        },",
        "        polygon.Place.Inside(index) => {",
        "            assert want_place[i] == 2u8",
        "            assert index == want_poly[i]",
        "        },",
        "    }",
        "}",
    ])


outer = [(0.0, 0.0), (10.0, 0.0), (12.0, 6.0), (8.0, 12.0), (0.0, 10.0), (-1.0, 4.0)]
hole_a = [(2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0), (2.0, 2.0)]
hole_b = [(6.0, 6.0), (9.0, 7.0), (7.0, 9.0), (6.0, 6.0)]
poly = Polygon(outer, [hole_a, hole_b])
level_probes = []
for ring in [poly.exterior, *poly.interiors]:
    for vx, vy in list(ring.coords)[:-1]:
        level_probes.extend([(vx, vy), (vx - 0.5, vy), (vx + 0.5, vy),
                             (vx - 0.125, vy), (vx + 0.125, vy)])
probes = (
    ring_probes(poly.exterior)
    + ring_probes(poly.interiors[0])
    + ring_probes(poly.interiors[1])
    + level_probes
    + [(0.5, 0.5), (5.0, 1.0), (8.0, 3.0), (1.0, 8.0), (5.5, 9.5),
       (3.0, 3.0), (7.5, 7.5), (-2.0, 5.0), (13.0, 5.0), (5.0, 12.5)]
)
record_locate("locate matches Shapely on a polygon with two holes, vertices, edges and level probes", [poly], probes)


def pr_ring(cx, cy, rx, ry, n, phase):
    pts = []
    for i in range(n):
        angle = phase + (i + (float(prng.random()) - 0.5) * 0.5) * (2.0 * np.pi / n)
        scale = 0.86 + 0.28 * float(prng.random())
        pts.append((round(cx + rx * scale * np.cos(angle), 5),
                    round(cy + ry * scale * np.sin(angle), 5)))
    pts.append(pts[0])
    return pts


wavy = Polygon(pr_ring(0.0, 0.0, 3.0, 2.5, 13, 0.2), [pr_ring(0.4, -0.2, 0.9, 0.7, 7, 0.5)])
wavy_probes = (
    ring_probes(wavy.exterior)
    + ring_probes(wavy.interiors[0])
    + [(float(prng.uniform(-3.6, 3.6)), float(prng.uniform(-3.1, 3.1))) for _ in range(40)]
)
for vx, vy in list(wavy.exterior.coords)[:-1] + list(wavy.interiors[0].coords)[:-1]:
    wavy_probes.extend([(vx - 0.2, vy), (vx + 0.2, vy)])
record_locate("locate matches Shapely on a wavy polygon with a hole and level probes", [wavy], wavy_probes)

sliver = Polygon([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0e-9)])
sliver_probes = (
    ring_probes(sliver.exterior)
    + [(0.25, 1.0e-10), (0.75, 1.0e-10), (0.5, 5.0e-10),
       (0.5, 5.1e-10), (0.5, 4.9e-10), (2.0, 0.0), (-1.0, 0.0)]
)
for y in [0.0, 1.0e-9]:
    for x in [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0]:
        sliver_probes.append((x, y))
record_locate("locate matches Shapely on a thin sliver and points level with its vertices", [sliver], sliver_probes)

tiny_sliver = Polygon([(0.1, 0.1), (0.1 + 1.0e-9, 0.1), (0.1, 0.1 + 1.0e-12)])
tiny_probes = (
    ring_probes(tiny_sliver.exterior)
    + [(0.1 + 2.0e-10, 0.1 + 2.0e-13), (0.1 + 5.0e-10, 0.1 + 1.0e-13),
       (0.2, 0.2), (0.1 - 1.0e-6, 0.1), (0.1, 0.1 + 1.0e-6)]
)
record_locate("locate matches Shapely on a tiny thin sliver", [tiny_sliver], tiny_probes)

utm_outer = [(500000.0, 5000000.0), (500120.0, 5000000.0), (500150.0, 5000080.0),
             (500050.0, 5000120.0), (499970.0, 5000060.0)]
utm_hole = [(500030.0, 5000030.0), (500080.0, 5000030.0), (500080.0, 5000070.0),
            (500030.0, 5000070.0)]
utm_poly = Polygon(utm_outer, [utm_hole])
utm_probes = (
    ring_probes(utm_poly.exterior)
    + ring_probes(utm_poly.interiors[0])
    + [(500000.5, 5000000.5), (500010.0, 5000050.0), (500110.0, 5000040.0),
       (500055.0, 5000050.0), (499960.0, 5000060.0), (500160.0, 5000080.0),
       (500050.0, 5000130.0)]
)
for vx, vy in (list(utm_poly.exterior.coords)[:-1]
               + list(utm_poly.interiors[0].coords)[:-1]):
    utm_probes.extend([(vx, vy), (vx - 10.0, vy), (vx + 10.0, vy),
                       (vx - 0.001, vy), (vx + 0.001, vy)])
record_locate("locate matches Shapely at UTM-sized metre coordinates", [utm_poly], utm_probes)

utm_sliver = Polygon([(500000.0, 5000000.0), (500001.0, 5000000.0),
                      (500000.0, 5000000.0 + 1.0e-7)])
utm_sliver_probes = (
    ring_probes(utm_sliver.exterior)
    + [(500000.5, 5000000.0 + 1.0e-8), (500000.5, 5000000.0 + 5.0e-8),
       (500000.5, 5000000.0 + 5.1e-8), (500000.5, 5000000.0 + 4.9e-8)]
)
for y in [5000000.0, 5000000.0 + 1.0e-7]:
    for x in [499999.0, 500000.0, 500000.5, 500001.0, 500002.0]:
        utm_sliver_probes.append((x, y))
record_locate("locate matches Shapely on a thin sliver at UTM-sized coordinates",
              [utm_sliver], utm_sliver_probes)

deg_outer = [(-93.02, 32.01), (-92.95, 32.0), (-92.91, 32.05), (-92.96, 32.09), (-93.03, 32.07)]
deg_hole = [(-92.99, 32.03), (-92.97, 32.03), (-92.97, 32.05), (-92.99, 32.05)]
deg_poly = Polygon(deg_outer, [deg_hole])
deg_probes = (
    ring_probes(deg_poly.exterior)
    + ring_probes(deg_poly.interiors[0])
    + [(-93.01, 32.03), (-92.94, 32.06), (-92.98, 32.04),
       (-92.90, 32.05), (-93.04, 32.05), (-92.96, 32.10)]
)
for vx, vy in (list(deg_poly.exterior.coords)[:-1]
               + list(deg_poly.interiors[0].coords)[:-1]):
    deg_probes.extend([(vx, vy), (vx - 0.001, vy), (vx + 0.001, vy),
                       (vx - 0.000001, vy), (vx + 0.000001, vy)])
record_locate("locate matches Shapely at degree-sized coordinates", [deg_poly], deg_probes)

touch_a = Polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)])
touch_b = Polygon([(2.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 0.0)])
overlap = Polygon([(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0), (1.0, 1.0)])
set_probes = (
    ring_probes(touch_a.exterior)
    + ring_probes(touch_b.exterior)
    + ring_probes(overlap.exterior)
    + [(1.0, 0.5), (3.0, 0.5), (2.0, 0.5), (2.0, 1.0), (2.0, 1.5),
       (2.0, 2.0), (2.0, 2.5), (2.5, 2.5), (1.5, 1.5), (-1.0, 1.0), (5.0, 1.0)]
)
record_locate("locate matches Shapely on touching and overlapping polygons",
              [touch_a, touch_b, overlap], set_probes)

open_tri = [(0.0, 0.0), (6.0, 0.0), (3.0, 1.5), (5.0, 5.0), (1.0, 5.0)]
open_hole = [(2.0, 0.8), (4.0, 0.8), (3.0, 1.2)]
open_poly = Polygon(open_tri, [open_hole])
open_probes = (
    ring_probes(open_poly.exterior)
    + ring_probes(open_poly.interiors[0])
    + [(3.0, 0.3), (3.0, 1.0), (3.0, 3.0), (-1.0, 3.0), (7.0, 3.0), (3.0, 6.0)]
)
record_locate("locate closes unclosed rings like Shapely", [open_poly], open_probes, open_rings=True)

# Labelled-region sizes, bounds and sums use their own RNG and explicit fixtures so earlier
# packages' recorded values do not move.
lrng = np.random.default_rng(20261227)


def label_region_arrays(labels, count):
    labels = np.asarray(labels, dtype=np.int32)
    counts = np.bincount(labels.ravel(), minlength=count + 1)
    objects = ndimage.find_objects(labels, max_label=count)
    assert len(objects) == count
    cells = []
    first_row = []
    end_row = []
    first_col = []
    end_col = []
    for k in range(count):
        obj = objects[k]
        present = int(counts[k + 1])
        if obj is None:
            assert present == 0
            cells.append(0)
            first_row.append(0)
            end_row.append(0)
            first_col.append(0)
            end_col.append(0)
        else:
            assert present > 0
            sr, sc = obj
            cells.append(present)
            first_row.append(int(sr.start))
            end_row.append(int(sr.stop))
            first_col.append(int(sc.start))
            end_col.append(int(sc.stop))
    return cells, first_row, end_row, first_col, end_col


def region_assertions(count, cells, first_row, end_row, first_col, end_col):
    return [
        f"let want_cells: Vec<u64> = {lit(cells, 'u64')}",
        f"let want_first_row: Vec<u64> = {lit(first_row, 'u64')}",
        f"let want_end_row: Vec<u64> = {lit(end_row, 'u64')}",
        f"let want_first_col: Vec<u64> = {lit(first_col, 'u64')}",
        f"let want_end_col: Vec<u64> = {lit(end_col, 'u64')}",
        "for i in 0..out.len() {",
        "    assert out[i].cells == want_cells[i]",
        "    assert out[i].first_row == want_first_row[i]",
        "    assert out[i].end_row == want_end_row[i]",
        "    assert out[i].first_col == want_first_col[i]",
        "    assert out[i].end_col == want_end_col[i]",
        "}",
    ]


def sum_assertions(count, sums):
    return [
        f"let want: Vec<f64> = {lit(sums, 'f64')}",
        "for i in 0..want.len() {",
        "    if want[i].is_nan() {",
        "        assert out[i].is_nan()",
        "    } else {",
        "        assert (out[i] - want[i]).abs() <= 1e-12",
        "    }",
        "}",
    ]


def record_label_regions(title, labels, count):
    labels = np.asarray(labels, dtype=np.int32)
    rows, cols = labels.shape
    arrays = label_region_arrays(labels, count)
    case("raster", title, [
        f"let labels: Vec<i32> = {lit(labels, 'i32')}",
        f"let out: Vec<raster.Region> = Vec.filled({count}, raster.Region.empty())",
        f"raster.label_regions(labels, {rows}, {cols}, {count}, mut out)?",
        *region_assertions(count, *arrays),
    ])


def record_label_sums(title, labels, values, count):
    labels = np.asarray(labels, dtype=np.int32)
    values = np.asarray(values, dtype=np.float64)
    rows, cols = labels.shape
    assert values.shape == labels.shape
    sums = np.atleast_1d(ndimage.sum(values, labels, index=np.arange(1, count + 1)))
    assert sums.shape == (count,)
    case("raster", title, [
        f"let labels: Vec<i32> = {lit(labels, 'i32')}",
        f"let values: Vec<f64> = {lit(values, 'f64')}",
        f"let out: Vec<f64> = Vec.filled({count}, 0.0f64)",
        f"raster.label_sum(labels, values, {rows}, {cols}, {count}, mut out)?",
        *sum_assertions(count, sums),
    ])


gap_labels = np.array([
    [1, 1, 0, 0, 4],
    [0, 1, 0, 0, 4],
    [0, 0, 0, 6, 0],
    [0, 2, 0, 0, 0],
], dtype=np.int32)
gap_values = np.array([
    [1.5, 2.5, 1000.0, 1000.0, np.nan],
    [3.0, -1.0, 1000.0, 1000.0, 5.0],
    [1000.0, 1000.0, 1000.0, 7.0, 1000.0],
    [1000.0, 11.0, 1000.0, 1000.0, 1000.0],
], dtype=np.float64)
gap_count = 7
gap_sums = np.atleast_1d(ndimage.sum(gap_values, gap_labels, index=np.arange(1, gap_count + 1)))
assert np.isnan(gap_sums[3]) and not np.isnan(gap_sums[0])
record_label_regions(
    "label_regions matches scipy with gaps, border regions and one-cell regions",
    gap_labels, gap_count)
record_label_sums(
    "label_sum matches scipy with gaps, border regions and one-cell regions",
    gap_labels, gap_values, gap_count)

label8_mask = (lrng.random((9, 11)) < 0.38).astype(np.uint8)
label8_labels, label8_count = ndimage.label(label8_mask, structure=np.ones((3, 3)))
assert label8_count > 4
label8_values = np.round(lrng.normal(size=(9, 11)) * 20.0, 3)
label8_sums = np.atleast_1d(
    ndimage.sum(label8_values, label8_labels, index=np.arange(1, label8_count + 1)))
label8_regions = label_region_arrays(label8_labels, label8_count)
case("raster", "label_regions match scipy on the output of label8", [
    f"let mask: Vec<u8> = {lit(label8_mask, 'u8')}",
    f"let want_labels: Vec<i32> = {lit(label8_labels, 'i32')}",
    "let labels: Vec<i32> = Vec.filled(99, 0i32)",
    "let got_count = raster.label8(mask, 9, 11, mut labels)?",
    f"assert got_count == {label8_count}u32",
    "assert labels == want_labels",
    "let count = got_count.to_u64()",
    "let out: Vec<raster.Region> = Vec.filled(count, raster.Region.empty())",
    "raster.label_regions(labels, 9, 11, count, mut out)?",
    *region_assertions(label8_count, *label8_regions),
])
case("raster", "label_sum matches scipy on the output of label8", [
    f"let mask: Vec<u8> = {lit(label8_mask, 'u8')}",
    f"let want_labels: Vec<i32> = {lit(label8_labels, 'i32')}",
    f"let values: Vec<f64> = {lit(label8_values, 'f64')}",
    "let labels: Vec<i32> = Vec.filled(99, 0i32)",
    "let got_count = raster.label8(mask, 9, 11, mut labels)?",
    f"assert got_count == {label8_count}u32",
    "assert labels == want_labels",
    "let count = got_count.to_u64()",
    "let out: Vec<f64> = Vec.filled(count, 0.0f64)",
    "raster.label_sum(labels, values, 9, 11, count, mut out)?",
    *sum_assertions(label8_count, label8_sums),
])

# Outline cases use their own RNG so earlier packages' recorded values do not move.
ornng = np.random.default_rng(20261226)


def outline_ring(coords, positive):
    pts = [(int(round(x)), int(round(y))) for x, y in coords]
    if pts and pts[0] == pts[-1]:
        pts = pts[:-1]
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                for i in range(len(pts)))
    if (area2 > 0) != positive:
        pts.reverse()
    k = len(pts)
    keep = []
    for i in range(k):
        a, b, c = pts[(i - 1) % k], pts[i], pts[(i + 1) % k]
        d1 = ((b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1]))
        d2 = ((c[0] > b[0]) - (c[0] < b[0]), (c[1] > b[1]) - (c[1] < b[1]))
        if d1 != d2:
            keep.append(b)
    pts = keep
    start = min(range(len(pts)), key=lambda i: pts[i])
    return pts[start:] + pts[:start]


def outline_edge_key(ring, cols):
    best = None
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        dx = (x1 > x0) - (x1 < x0)
        dy = (y1 > y0) - (y1 < y0)
        x, y = x0, y0
        while (x, y) != (x1, y1):
            nx, ny = x + dx, y + dy
            if dx == 1 and dy == 0:
                r0, c0, side = y, x, 0
            elif dx == 0 and dy == 1:
                r0, c0, side = y, x - 1, 1
            elif dx == -1 and dy == 0:
                r0, c0, side = y - 1, x - 1, 2
            else:
                r0, c0, side = y - 1, x, 3
            key = (r0 * cols + c0) * 4 + side
            if best is None or key < best:
                best = key
            x, y = nx, ny
    return best


def outline_reference(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    rows, cols = mask.shape
    cells = [box(int(c), int(r), int(c) + 1, int(r) + 1)
             for r in range(rows) for c in range(cols) if mask[r, c] != 0]
    polys_sh = []
    if cells:
        geom = shapely.union_all(cells)
        if geom.geom_type == "Polygon":
            polys_sh = [geom]
        elif geom.geom_type == "MultiPolygon":
            polys_sh = list(geom.geoms)
        else:
            polys_sh = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
    polys = []
    for poly in polys_sh:
        ext = outline_ring(poly.exterior.coords, True)
        holes = [outline_ring(ring.coords, False) for ring in poly.interiors]
        first = None
        for r in range(rows):
            for c in range(cols):
                if mask[r, c] and poly.covers(Point(c + 0.5, r + 0.5)):
                    first = r * cols + c
                    break
            if first is not None:
                break
        assert first is not None
        holes.sort(key=lambda ring: outline_edge_key(ring, cols))
        polys.append((first, ext, holes))
    polys.sort(key=lambda item: item[0])
    coords, rings, polygon_starts = [], [], []
    for _, ext, holes in polys:
        polygon_starts.append(len(rings))
        for ring in [ext] + holes:
            rings.append(len(coords) // 2)
            for x, y in ring:
                coords.extend([x, y])
    return coords, rings, polygon_starts


def outline_case(title, mask):
    mask = np.asarray(mask, dtype=np.uint8)
    rows, cols = mask.shape
    want_coords, want_rings, want_polys = outline_reference(mask)
    body = [
        f"let mask: Vec<u8> = {lit(mask, 'u8')}",
        f"let coords: Vec<i64> = Vec.filled({len(want_coords)}, 0i64)",
        f"let rings: Vec<u64> = Vec.filled({len(want_rings)}, 0u64)",
        f"let polys: Vec<u64> = Vec.filled({len(want_polys)}, 0u64)",
        f"let sizes = outline.sizes(mask, {rows}, {cols})?",
        f"assert sizes.coords == {len(want_coords)}u64",
        f"assert sizes.rings == {len(want_rings)}u64",
        f"assert sizes.polygons == {len(want_polys)}u64",
        f"let got = outline.trace(mask, {rows}, {cols}, mut coords, mut rings, mut polys)?",
        "assert got.coords == sizes.coords && got.rings == sizes.rings && got.polygons == sizes.polygons",
    ]
    if want_coords:
        body.append(f"let want_coords: Vec<i64> = {lit(want_coords, 'i64')}")
        body.append("assert coords == want_coords")
    else:
        body.append("assert coords.len() == 0")
    if want_rings:
        body.append(f"let want_rings: Vec<u64> = {lit(want_rings, 'u64')}")
        body.append("assert rings == want_rings")
    else:
        body.append("assert rings.len() == 0")
    if want_polys:
        body.append(f"let want_polys: Vec<u64> = {lit(want_polys, 'u64')}")
        body.append("assert polys == want_polys")
    else:
        body.append("assert polys.len() == 0")
    case("outline", title, body)


outline_case("outline one cell matches Shapely union of boxes", [[1]])
outline_case("outline L shape matches Shapely and drops collinear points", [[1, 1], [1, 0]])
outline_case("outline ring with a hole matches Shapely", [
    [1, 1, 1],
    [1, 0, 1],
    [1, 1, 1],
])
outline_case("outline diagonal regions are separate polygons like Shapely", [
    [1, 0],
    [0, 1],
])
outline_case("outline holes meeting at a corner stay separate like Shapely", [
    [1, 1, 1, 1],
    [1, 0, 1, 1],
    [1, 1, 0, 1],
    [1, 1, 1, 1],
])
ring_island = np.zeros((7, 7), np.uint8)
ring_island[1:6, 1:6] = 1
ring_island[2:5, 2:5] = 0
ring_island[3, 3] = 1
outline_case("outline island inside a hole matches Shapely", ring_island)
nested = np.zeros((9, 9), np.uint8)
nested[1:8, 1:8] = 1
nested[2:7, 2:7] = 0
nested[3:6, 3:6] = 1
nested[4, 4] = 0
outline_case("outline island with its own hole matches Shapely", nested)
for title, shape, density in (
    ("outline random mask 1 matches Shapely", (5, 7), 0.45),
    ("outline random mask 2 matches Shapely", (7, 5), 0.6),
    ("outline random mask 3 matches Shapely", (6, 8), 0.35),
):
    outline_case(title, (ornng.random(shape) < density).astype(np.uint8))

# Principal-axis and 2x2 eigen cases use their own RNG and explicit fixtures so earlier
# packages' recorded values do not move.
erng = np.random.default_rng(20261228)


def record_eigh2(title, a, b, c):
    matrix = np.array([[a, b], [b, c]], dtype=np.float64)
    values, vectors = np.linalg.eigh(matrix)
    axis = vectors[:, 1]
    case("vector", title, [
        f"let e = vector.eigh2({float(a)!r}, {float(b)!r}, {float(c)!r})?",
        f"assert close_rel(e.small, {float(values[0])!r})",
        f"assert close_rel(e.large, {float(values[1])!r})",
        f"assert close_rel(e.x, {float(axis[0])!r})",
        f"assert close_rel(e.y, {float(axis[1])!r})",
    ])


record_eigh2("eigh2 matches numpy when b is 0 and the first diagonal is larger", 2.0, 0.0, 1.0)
record_eigh2("eigh2 matches numpy when b is 0 and the second diagonal is larger", 1.0, 0.0, 2.0)
record_eigh2("eigh2 matches numpy when b is 0 and both diagonals are negative", -1.0, 0.0, -2.0)
record_eigh2("eigh2 matches numpy with equal eigenvalues", 1.5, 0.0, 1.5)
record_eigh2("eigh2 matches numpy for the zero matrix", 0.0, 0.0, 0.0)
record_eigh2("eigh2 matches numpy with a negative off-diagonal", 3.0, -1.0, 1.0)
record_eigh2("eigh2 matches numpy with a positive off-diagonal", 3.0, 1.0, 1.0)
record_eigh2("eigh2 matches numpy on a trace-zero matrix", 0.0, -1.0, 0.0)
record_eigh2("eigh2 matches numpy with nearly equal eigenvalues", 1.0, 1.0e-8, 1.0 + 1.0e-12)
record_eigh2("eigh2 matches numpy when b is below the diagonal split tolerance", 1.0, 1.0e-16, 1.0)
record_eigh2("eigh2 matches numpy scaled by 1e-12", 2.0e-12, 1.0e-12, 2.0e-12)
record_eigh2("eigh2 matches numpy scaled by 1e12", 3.0e12, -1.0e12, 1.0e12)
record_eigh2("eigh2 matches numpy with negative trace and positive off-diagonal", -3.0, 1.0, 1.0)
record_eigh2("eigh2 matches numpy with negative trace and negative off-diagonal", -2.0, -1.5, 0.5)
record_eigh2(
    "eigh2 matches numpy with tiny b above the outer split threshold and one zero diagonal",
    1.0, 1.0e-160, 0.0)
record_eigh2(
    "eigh2 matches numpy with tiny b above the outer split threshold on unequal diagonals",
    0.8088850788127614, 3.689543333856865e-17, 0.13653309878867698)

eigh_rng = np.random.default_rng(20261231)
for case_index in range(40):
    scale = 10.0 ** int(eigh_rng.integers(-12, 13))
    kind = case_index % 8
    if kind == 0:
        a = float(eigh_rng.normal()) * scale
        c = float(eigh_rng.normal()) * scale
        b = (float(eigh_rng.choice([-1.0, 1.0]))
             * np.sqrt(abs(a * c)) * 2.0 ** -53 * float(eigh_rng.uniform(0.25, 4.0)))
    elif kind == 1:
        a = float(eigh_rng.normal()) * scale
        c = 0.0
        b = float(eigh_rng.normal()) * scale * 10.0 ** (-int(eigh_rng.integers(160, 180)))
    elif kind == 2:
        a = 0.0
        c = 0.0
        b = float(eigh_rng.normal()) * scale * 10.0 ** (-int(eigh_rng.integers(150, 180)))
    elif kind == 3:
        a = float(eigh_rng.normal()) * scale
        c = float(eigh_rng.normal()) * scale
        b = float(eigh_rng.normal()) * scale * 10.0 ** (-int(eigh_rng.integers(10, 18)))
    elif kind == 4:
        a = float(eigh_rng.normal()) * scale
        c = a + float(eigh_rng.normal()) * scale * 1.0e-12
        b = float(eigh_rng.normal()) * scale * 10.0 ** (-int(eigh_rng.integers(8, 17)))
    elif kind == 5:
        a = -abs(float(eigh_rng.normal())) * scale
        c = -abs(float(eigh_rng.normal())) * scale
        b = float(eigh_rng.normal()) * scale
    elif kind == 6:
        a = -abs(float(eigh_rng.normal())) * scale
        c = -abs(float(eigh_rng.normal())) * scale
        b = float(eigh_rng.normal()) * scale * 10.0 ** (-int(eigh_rng.integers(10, 18)))
    else:
        a = float(eigh_rng.normal()) * scale
        c = float(eigh_rng.normal()) * scale
        b = float(eigh_rng.normal()) * scale * 1.0e-16
    record_eigh2(f"eigh2 matches numpy on random near-diagonal matrix {case_index}", a, b, c)


def principal_axis_reference(pts, all_equal=False):
    pts = np.asarray(pts, dtype=np.float64)
    n = pts.shape[0]
    if all_equal:
        _, vectors = np.linalg.eigh(np.zeros((2, 2), dtype=np.float64))
        axis = vectors[:, 1]
        return (float(pts[0, 0]), float(pts[0, 1]), float(axis[0]), float(axis[1]),
                0.0, 0.0, 0.0, 0.0)
    center = pts.mean(axis=0)
    centered = pts - center
    cov = (centered.T @ centered) / n
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, 1]
    projections = centered @ axis
    return (float(center[0]), float(center[1]), float(axis[0]), float(axis[1]),
            float(values[0]), float(values[1]),
            float(projections.min()), float(projections.max()))


def record_principal_axis(title, pts, all_equal=False):
    coords = [float(v) for p in pts for v in p]
    center_x, center_y, axis_x, axis_y, var_small, var_large, min_p, max_p = (
        principal_axis_reference(pts, all_equal))
    case("vector", title, [
        f"let pts: Vec<f64> = {lit(coords, 'f64')}",
        "let p = vector.principal_axis(pts)?",
        f"assert close_rel(p.center_x, {center_x!r})",
        f"assert close_rel(p.center_y, {center_y!r})",
        f"assert close_rel(p.axis_x, {axis_x!r})",
        f"assert close_rel(p.axis_y, {axis_y!r})",
        f"assert close_rel(p.variance_small, {var_small!r})",
        f"assert close_rel(p.variance_large, {var_large!r})",
        f"assert close_rel(p.min_projection, {min_p!r})",
        f"assert close_rel(p.max_projection, {max_p!r})",
    ])


grid_pts = [
    (500000.0 + c * 30.0, 5000000.0 + r * 30.0)
    for r in range(5) for c in range(7)
]
record_principal_axis(
    "principal_axis matches numpy on grid cells at UTM coordinates", grid_pts)

angle = 0.7
rotated_pts = [
    (round(500000.0 + c * 30.0 * np.cos(angle) - r * 20.0 * np.sin(angle), 3),
     round(5000000.0 + c * 30.0 * np.sin(angle) + r * 20.0 * np.cos(angle), 3))
    for r in range(4) for c in range(9)
]
record_principal_axis(
    "principal_axis matches numpy on rotated grid cells at UTM coordinates", rotated_pts)

scattered_pts = [
    (round(500000.0 + float(erng.uniform(-120.0, 120.0)), 3),
     round(5000000.0 + float(erng.uniform(-80.0, 80.0)), 3))
    for _ in range(19)
]
record_principal_axis(
    "principal_axis matches numpy on a scattered cloud at UTM coordinates", scattered_pts)
record_principal_axis(
    "principal_axis matches numpy for one point", [(500000.0, 5000000.0)])
equal_pts = [(512345.6789, 4987654.321)] * 7
record_principal_axis(
    "principal_axis matches numpy for all equal points at UTM coordinates",
    equal_pts, all_equal=True)


def principal_axis_lcg_points(count):
    mask = (1 << 64) - 1
    state = 0x9E3779B97F4A7C15
    pts = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        dx = ((state >> 11) / 9007199254740992.0 - 0.5) * 200.0
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        dy = ((state >> 11) / 9007199254740992.0 - 0.5) * 50.0
        pts.append((500000.0 + dx, 5000000.0 + dy))
    return pts


large_pts = principal_axis_lcg_points(100000)
(cx, cy, ax, ay, var_small, var_large, min_p, max_p) = principal_axis_reference(large_pts)
case("vector", "principal_axis matches numpy on 100,000 points around UTM coordinates", [
    "let n: u64 = 100000",
    "let state: u64 = 0x9e3779b97f4a7c15",
    "let pts: Vec<f64> = Vec.with_capacity(n * 2)",
    "for _ in 0..n {",
    "    state = std.u64.wrapping_add(std.u64.wrapping_mul(state, 6364136223846793005u64), 1442695040888963407u64)",
    "    let dx = (((state >> 11).to_f64() / 9007199254740992.0) - 0.5) * 200.0",
    "    state = std.u64.wrapping_add(std.u64.wrapping_mul(state, 6364136223846793005u64), 1442695040888963407u64)",
    "    let dy = (((state >> 11).to_f64() / 9007199254740992.0) - 0.5) * 50.0",
    "    pts.push(500000.0 + dx)",
    "    pts.push(5000000.0 + dy)",
    "}",
    "let p = vector.principal_axis(pts)?",
    f"assert close_rel(p.center_x, {cx!r})",
    f"assert close_rel(p.center_y, {cy!r})",
    f"assert close_rel(p.axis_x, {ax!r})",
    f"assert close_rel(p.axis_y, {ay!r})",
    f"assert close_rel(p.variance_small, {var_small!r})",
    f"assert close_rel(p.variance_large, {var_large!r})",
    f"assert close_rel(p.min_projection, {min_p!r})",
    f"assert close_rel(p.max_projection, {max_p!r})",
])

if "vector" in files:
    files["vector"].insert(0,
        "priv fn close_rel(got: f64, want: f64) -> bool {\n"
        "    if want == 0.0 { got == 0.0 } else { (got - want).abs() <= 1e-12 * want.abs() }\n"
        "}\n")


def record_points(title, pts, queries, unique=False):
    pts = np.asarray(pts, dtype=np.float64)
    qs = np.asarray(queries, dtype=np.float64)
    want_dist, want_scipy_idx = cKDTree(pts).query(qs, k=1)
    # SciPy supplies the distances. cKDTree promises no order for ties, so the recorded
    # winning index follows the package rule: the lowest index among equally near points
    # (numpy.argmin returns the first minimum).
    want_idx = []
    for j, q in enumerate(qs):
        d2 = ((pts - q) ** 2).sum(axis=1)
        i = int(np.argmin(d2))
        want_idx.append(i)
        assert abs(float(want_dist[j]) - float(np.sqrt(d2[i]))) <= 1e-9
        if unique:
            assert int(np.count_nonzero(d2 == d2.min())) == 1
            assert int(want_scipy_idx[j]) == i
    case("vector", title, [
        f"let points: Vec<f64> = {lit(pts, 'f64')}",
        "let index = vector.Points.build(points)?",
        f"let queries: Vec<f64> = {lit(qs, 'f64')}",
        f"let want_dist: Vec<f64> = {lit(want_dist, 'f64')}",
        f"let want_idx: Vec<u64> = {lit(want_idx, 'u64')}",
        "for q in 0..want_dist.len() {",
        "    let hit = index.nearest(queries[q * 2], queries[q * 2 + 1])",
        "    assert (hit.distance - want_dist[q]).abs() <= 1e-9",
        "    assert hit.point == want_idx[q]",
        "}",
    ])


point_rng = np.random.default_rng(20261226)
random_point_set = np.round(point_rng.uniform(0.0, 100.0, (24, 2)), 4)
random_queries = np.round(point_rng.uniform(-20.0, 120.0, (12, 2)), 4)
record_points("Points.nearest matches SciPy cKDTree on random points",
              random_point_set, random_queries, unique=True)
grid_points = [(float(x), float(y)) for y in range(0, 50, 10) for x in range(0, 40, 10)]
grid_queries = [(5.0, 5.0), (5.0, 0.0), (0.0, 5.0), (15.0, 5.0), (10.0, 10.0),
                (25.0, 35.0), (-5.0, -5.0), (35.0, 45.0), (20.0, 20.0), (17.0, 33.0)]
record_points("Points.nearest matches SciPy cKDTree distances on grid cell ties",
              grid_points, grid_queries)
duplicate_points = [(1.0, 1.0), (1.0, 1.0), (3.0, 3.0), (1.0, 1.0), (3.0, 3.0),
                    (-2.0, 4.0), (3.0, 3.0), (1.0, 1.0), (6.0, -1.0), (1.0, 1.0)]
duplicate_queries = [(1.0, 1.0), (3.0, 3.0), (2.0, 2.0), (0.0, 0.0), (2.5, 3.0),
                     (6.0, -1.0), (-1.0, 4.5)]
record_points("Points.nearest matches SciPy cKDTree distances on duplicates",
              duplicate_points, duplicate_queries)
record_points("Points.nearest matches SciPy cKDTree on all equal points",
              [(2.5, -1.25)] * 8, [(0.0, 0.0), (2.5, -1.25), (9.0, 4.0)])

def record_line_coverage(title, line, cover_polys, open_rings=False):
    for poly in cover_polys:
        assert poly.is_valid, title
    union = shapely.union_all(cover_polys)
    geom = LineString(line)
    want_covered = geom.intersection(union).length
    want_total = geom.length
    coords, rings, poly_starts = polygon_input(cover_polys, open_rings)
    body = [
        f"let coords: Vec<f64> = {lit(coords, 'f64')}",
        f"let rings: Vec<u64> = {lit(rings, 'u64')}",
        f"let polygons: Vec<u64> = {lit(poly_starts, 'u64')}",
        f"let line: Vec<f64> = {lit(flat(line), 'f64')}",
        "let ps = polygon.Polygons.build(coords, rings, polygons)?",
        "let got = ps.covered_length(line)?",
        "assert got.0 >= 0.0 && got.0 <= got.1",
    ]
    if want_covered == 0.0:
        body.append("assert got.0 == 0.0")
    else:
        body.append(f"assert (got.0 - {want_covered!r}).abs() <= 1e-9 * {want_covered!r}")
    if want_total == 0.0:
        body.append("assert got.1 == 0.0")
    else:
        body.append(f"assert (got.1 - {want_total!r}).abs() <= 1e-9 * {want_total!r}")
    case("polygon", title, body)


def record_area_coverage(title, target_poly, cover_polys, scan_lines=256):
    assert target_poly.is_valid, title
    for poly in cover_polys:
        assert poly.is_valid, title
    union = shapely.union_all(cover_polys)
    want_covered = target_poly.intersection(union).area
    want_total = target_poly.area
    tol = 0.01 * want_total
    t_coords, t_rings, _ = polygon_input([target_poly])
    c_coords, c_rings, c_polys = polygon_input(cover_polys)
    case("polygon", title, [
        f"let coords: Vec<f64> = {lit(t_coords, 'f64')}",
        f"let rings: Vec<u64> = {lit(t_rings, 'u64')}",
        f"let cover_coords: Vec<f64> = {lit(c_coords, 'f64')}",
        f"let cover_rings: Vec<u64> = {lit(c_rings, 'u64')}",
        f"let cover_polygons: Vec<u64> = {lit(c_polys, 'u64')}",
        "let ps = polygon.Polygons.build(cover_coords, cover_rings, cover_polygons)?",
        f"let got = ps.covered_area(coords, rings, {scan_lines})?",
        "assert got.0 >= 0.0 && got.0 <= got.1",
        f"assert (got.0 - {want_covered!r}).abs() <= {tol!r}",
        f"assert (got.1 - {want_total!r}).abs() <= {tol!r}",
    ])


record_line_coverage(
    "covered_length matches Shapely through a polygon with holes",
    [(-2.0, 3.0), (5.0, 3.0), (5.0, 8.0), (13.0, 8.0)],
    [Polygon(outer, [hole_a, hole_b])])

cover_a = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 0.0)])
cover_b = Polygon([(2.0, 1.0), (6.0, 1.0), (6.0, 5.0), (2.0, 5.0), (2.0, 1.0)])
record_line_coverage(
    "covered_length matches Shapely on overlapping cover polygons",
    [(-1.0, 2.5), (7.0, 2.5)],
    [cover_a, cover_b])
record_line_coverage(
    "covered_length matches Shapely on a diagonal through overlapping cover polygons",
    [(-1.0, 0.0), (7.0, 4.5)],
    [cover_a, cover_b])

border_a = Polygon([(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0), (0.0, 0.0)])
border_b = Polygon([(3.0, 0.0), (6.0, 0.0), (6.0, 3.0), (3.0, 3.0), (3.0, 0.0)])
record_line_coverage(
    "covered_length matches Shapely along a shared border",
    [(3.0, -1.0), (3.0, 4.0)],
    [border_a, border_b])

sliver_line_cover = Polygon([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0e-9), (0.0, 0.0)])
record_line_coverage(
    "covered_length matches Shapely on a thin sliver",
    [(0.0, 5.0e-10), (1.0, 5.0e-10)],
    [sliver_line_cover])

inside_cover = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
record_line_coverage(
    "covered_length matches Shapely for a line fully inside",
    [(2.0, 2.0), (8.0, 8.0)],
    [inside_cover])
record_line_coverage(
    "covered_length matches Shapely for a line fully outside",
    [(20.0, 0.0), (30.0, 5.0)],
    [inside_cover])

slanted = Polygon([(0.1, 0.2), (1.3, 0.7), (1.1, 1.4), (0.1, 0.2)])
record_line_coverage(
    "covered_length matches Shapely on a near-parallel slanted edge",
    [(-1.1, -0.3), (2.5, 1.2)],
    [slanted])
shallow = Polygon([(0.0, 0.0), (1.0, 0.3), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)])
record_line_coverage(
    "covered_length matches Shapely on a shallow crossing",
    [(0.0, 0.1), (1.0, 0.1 + 1.0e-10)],
    [shallow])

area_target = Polygon(outer, [hole_a, hole_b])
area_cover_a = Polygon([(-3.0, -1.0), (6.0, -1.0), (6.0, 8.0), (-3.0, 8.0), (-3.0, -1.0)])
area_cover_b = Polygon([(3.0, 3.0), (11.0, 3.0), (11.0, 11.0), (3.0, 11.0), (3.0, 3.0)])
record_area_coverage(
    "covered_area matches Shapely on a polygon with holes and overlapping cover",
    area_target,
    [area_cover_a, area_cover_b])

record_area_coverage(
    "covered_area matches Shapely on a wavy polygon with a hole fully covered",
    wavy,
    [Polygon([(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0), (-10.0, -10.0)])])

area_square = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
area_overlap_a = Polygon([(0.0, 0.0), (7.0, 0.0), (7.0, 4.0), (0.0, 4.0), (0.0, 0.0)])
area_overlap_b = Polygon([(3.0, 2.0), (10.0, 2.0), (10.0, 8.0), (3.0, 8.0), (3.0, 2.0)])
record_area_coverage(
    "covered_area matches Shapely on partially overlapping cover polygons",
    area_square,
    [area_overlap_a, area_overlap_b])

sliver_area_target = Polygon([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0e-9), (0.0, 0.0)])
sliver_area_cover = Polygon([(-1.0, -1.0), (0.5, -1.0), (0.5, 1.0), (-1.0, 1.0), (-1.0, -1.0)])
record_area_coverage(
    "covered_area matches Shapely on a thin sliver",
    sliver_area_target,
    [sliver_area_cover])

record_area_coverage(
    "covered_area matches Shapely for a polygon fully inside",
    Polygon([(2.0, 2.0), (4.0, 2.0), (4.0, 5.0), (1.0, 6.0), (2.0, 2.0)]),
    [inside_cover])
record_area_coverage(
    "covered_area matches Shapely for a polygon fully outside",
    Polygon([(20.0, 20.0), (25.0, 20.0), (25.0, 25.0), (20.0, 25.0), (20.0, 20.0)]),
    [inside_cover])



def costpath_substitute(cost):
    """The cost substitution of the `costpath` namespace doc comment, written from its text."""
    positive = cost[np.isfinite(cost) & (cost > 0)]
    lowest, highest = (positive.min(), positive.max()) if positive.size else (None, None)
    penalty = 10.0 if highest is None else min(max(10.0 * highest, 1.0), 1.0e12)
    floor = 1.0e-3 if lowest is None else 1.0e-3 * lowest
    raised = np.where(np.isfinite(cost), np.maximum(cost, floor), penalty)
    return np.clip(raised, 1.0e-9, 1.0e12)


def record_substituted_cost(title, cost, sampling, start, end, raw_reachable):
    rows, cols = cost.shape
    first, last = divmod(start, cols), divmod(end, cols)
    raw, _ = MCP_Geometric(cost, sampling=sampling).find_costs([first], [last])
    assert np.isfinite(raw[last]) == raw_reachable
    effective = costpath_substitute(cost)
    total, _ = MCP_Geometric(effective, sampling=sampling).find_costs([first], [last])
    sy, sx = sampling
    case("costpath", title, [
        f"let cost: Vec<f64> = {lit(cost, 'f64')}",
        f"let effective: Vec<f64> = {lit(effective, 'f64')}",
        f"let path: Vec<u32> = Vec.filled({rows * cols}, 0u32)",
        f"let n = costpath.least_cost(cost, {rows}, {cols}, {sy!r}, {sx!r}, {start}, {end}, mut path)?.to_u64()",
        f"assert n > 0 && path[0] == {start} && path[n - 1] == {end}",
        "let total: f64 = 0.0",
        "for i in 1..n {",
        "    let a = path[i - 1].to_u64()",
        "    let b = path[i].to_u64()",
        f"    let (ar, ac, br, bc) = (a / {cols}, a % {cols}, b / {cols}, b % {cols})",
        "    assert a != b && ar <= br + 1 && br <= ar + 1 && ac <= bc + 1 && bc <= ac + 1",
        f"    let step = if ar == br {{ {sx!r} }} else if ac == bc {{ {sy!r} }} else {{ std.f64.hypot({sy!r}, {sx!r}) }}",
        "    total += 0.5 * (effective[a] + effective[b]) * step",
        "}",
        f"assert (total - {float(total[last])!r}).abs() <= {1.0e-9 * max(1.0, float(total[last]))!r}"])


# Literal grids and a local generator only, so the shared `rng` is not drawn from.
# MCP_Geometric on the RAW grid reports the end of this one unreachable: column 2 is all +inf or negative.
record_substituted_cost(
    "least_cost crosses a wall of inf and negative cells that stops scikit-image on the raw grid",
    np.array([[2.0, 3.0, np.inf, 1.0, 4.0],
              [1.0, 0.0, -5.0, 2.0, 2.0],
              [5.0, 2.0, np.inf, 0.0, 1.0],
              [3.0, 1.0, np.inf, 6.0, 2.0]]),
    (10.0, 7.0), 0, 19, raw_reachable=False)
record_substituted_cost(
    "least_cost matches scikit-image on the substituted grid with inf, negative and zero cells",
    np.array([[1.0, 1.0, np.inf, 1.0, 1.0, 1.0],
              [1.0, np.inf, np.inf, 1.0, -1.0, 1.0],
              [1.0, 1.0, 0.0, np.inf, np.inf, 1.0],
              [4.0, -2.0, 1.0, 1.0, np.inf, 1.0],
              [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
    (1.0, 1.0), 0, 5, raw_reachable=True)
_special_rng = np.random.default_rng(20270101)
_special = np.round(1.0 + 9.0 * _special_rng.random((7, 8)), 3)
_special.ravel()[1 + _special_rng.choice(54, 12, replace=False)] = np.repeat([np.inf, -1.0, 0.0], 4)
record_substituted_cost(
    "least_cost matches scikit-image on a substituted random grid",
    _special, (30.0, 20.0), 0, 55, raw_reachable=True)

out = Path(sys.argv[1])
for pkg, cases in files.items():
    p = out / "pkg" / pkg
    p.mkdir(parents=True, exist_ok=True)
    (p / "reference_tests.blood").write_text(
        f"/// Generated by oracle/small_cases.py from the versions in oracle/requirements.txt.\n"
        f"namespace {pkg}.reference_tests\n\n" + "\n".join(cases))
