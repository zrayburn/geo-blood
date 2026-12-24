"""Records small reference cases from SciPy, scikit-image, Pillow, pyproj and tifffile as Blood tests.

    python oracle/small_cases.py OUT_DIR      # writes OUT_DIR/pkg/<name>/reference_tests.blood

Run it with the versions in requirements.txt. The seed is fixed, so the output only changes when a
case or a library version does. Edit the cases here, never in the generated files.
"""
import io
import sys
from pathlib import Path

import numpy as np
import pyproj
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.graph import MCP_Geometric

rng = np.random.default_rng(20261223)
files: dict[str, list[str]] = {}


def lit(a, kind):
    a = np.asarray(a).ravel()
    if kind in ("f64", "f32"):
        cells = [f"{float(v)!r}" for v in a]
    else:
        cells = [str(int(v)) for v in a]
    cells[0] += {"f64": "f64", "f32": "f32"}.get(kind, kind)
    return f"[{', '.join(cells)}]"


def case(pkg, title, body):
    files.setdefault(pkg, []).append(f'test "{title}" {{\n' + "".join(f"    {x}\n" for x in body) + "}\n")


def close(got, want, tol):
    return [f"for i in 0..{want}.len() {{ assert ({got}[i] - {want}[i]).abs() <= {tol} }}"]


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
        f"raster.edt(mask, {r}, {c}, {sy}, {sx}, mut dist, mut idx)",
        "assert idx == near",
        *close("dist", "want", "1e-12")])

mask = (rng.random((7, 9)) < 0.42).astype(np.uint8)
labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
case("raster", "label8 matches scipy", [
    f"let mask: Vec<u8> = {lit(mask, 'u8')}",
    f"let want: Vec<i32> = {lit(labels, 'i32')}",
    f"let out: Vec<i32> = Vec.filled({mask.size}, 0i32)",
    f"assert raster.label8(mask, 7, 9, mut out) == {count}",
    "assert out == want"])

z = np.round(rng.random((6, 5)) * 200, 2).astype(np.float32)
smooth = ndimage.uniform_filter(z, size=(3, 5), mode="nearest")
case("raster", "uniform_filter matches scipy on float32 with mode nearest", [
    f"let z: Vec<f64> = {lit(z, 'f64')}",
    f"let want: Vec<f64> = {lit(smooth, 'f64')}",
    "let out: Vec<f64> = Vec.filled(30, 0.0f64)",
    "raster.uniform_filter(z, 6, 5, 3, 5, mut out)",
    *close("out", "want", "1e-4")])

cost = np.round(1 + rng.random((6, 8)) * 9, 3)
path, _ = None, None
mcp = MCP_Geometric(cost, sampling=(10.0, 7.0))
mcp.find_costs([(0, 0)], [(5, 7)])
path = [r * 8 + c for r, c in mcp.traceback((5, 7))]
case("costpath", "least_cost matches scikit-image", [
    f"let cost: Vec<f64> = {lit(cost, 'f64')}",
    f"let want: Vec<u32> = {lit(path, 'u32')}",
    "let path: Vec<u32> = Vec.filled(48, 0u32)",
    "let n = costpath.least_cost(cost, 6, 8, 10.0, 7.0, 0, 47, mut path)",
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
    "draw.draw(ops, pts, 11, 14, mut out)",
    "assert out == want"])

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


def utm_zone(lon, lat):
    zone = min(max(int(np.floor((lon + 180.0) / 6.0)) + 1, 1), 60)
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        zone = 32
    elif 72.0 <= lat < 84.0:
        if 0.0 <= lon < 9.0:
            zone = 31
        elif 9.0 <= lon < 21.0:
            zone = 33
        elif 21.0 <= lon < 33.0:
            zone = 35
        elif 33.0 <= lon < 42.0:
            zone = 37
    return zone


# PROJ has no UTM zone lookup with the Norway/Svalbard exceptions, so these expected
# zones come from the standard UTM grid rule computed here.
zone_pts = [
    (-91.13, 32.41), (179.9, 0.0), (-179.9, 0.0), (0.0, 0.0), (-3.0, 0.0), (12.0, 0.0),
    (4.0, 60.0), (2.9, 60.0), (3.0, 60.0), (11.9, 60.0), (12.0, 60.0),
    (5.0, 55.9), (5.0, 56.0), (5.0, 63.9), (5.0, 64.0),
    (4.0, 71.9), (4.0, 72.0), (4.0, 83.9), (4.0, 84.0),
    (8.9, 75.0), (9.0, 75.0), (10.0, 71.9), (10.0, 72.0), (10.0, 83.9), (10.0, 84.0),
    (20.9, 75.0), (21.0, 75.0), (32.9, 75.0), (33.0, 75.0), (41.9, 75.0), (42.0, 75.0),
    (-1.0, 75.0), (0.0, 75.0), (5.0, -12.0), (-91.13, -12.75),
]
zone_want = [utm_zone(lon, lat) for lon, lat in zone_pts]
case("utm", "zone_for matches the UTM grid with Norway and Svalbard exceptions", [
    f"let pts: Vec<f64> = {lit(zone_pts, 'f64')}",
    f"let want: Vec<u32> = {lit(zone_want, 'u32')}",
    "for i in 0..want.len() { assert utm.zone_for(pts[i * 2], pts[i * 2 + 1]) == want[i] }"])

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
        "assert out == want"])

out = Path(sys.argv[1])
for pkg, cases in files.items():
    p = out / "pkg" / pkg
    p.mkdir(parents=True, exist_ok=True)
    (p / "reference_tests.blood").write_text(
        f"/// Generated by oracle/small_cases.py from the versions in oracle/requirements.txt.\n"
        f"namespace {pkg}.reference_tests\n\n" + "\n".join(cases))
