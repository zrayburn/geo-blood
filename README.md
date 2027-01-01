# geo-blood

Small geospatial packages for [Blood](https://github.com/anomalyco/blood): grid kernels, least-cost paths, GeoTIFF, GeoJSON
masks, UTM and vector geometry. Pure Blood, no capabilities, no C. They also build to one WebAssembly module with no imports.

**Early.** Blood is pre-alpha, and the interfaces here will change before 1.0. The compiler is pinned to 0.0.26.

**Known problems.** Interfaces will still change before `v0.1.0`; see the
[issues](https://github.com/zrayburn/geo-blood/issues). Malformed input no longer traps, with one exception: calls
into the `wasm` exports with overlapping buffers (below). Every package rejects malformed input
with typed errors: `raster` fails with `raster.BadShape` (and accepts empty grids except an empty percentile sample),
`costpath` with `costpath.Error`, `geotiff` with `geotiff.BadTiff`, `geojson` with `geojson.Error` (plus
`std.json.Bad` for malformed JSON), `utm` with `utm.BadUtm`, `draw` with `draw.Error`, `morphology` with
`morphology.BadInput`, `skeleton` with `skeleton.BadGrid`, `outline` with `outline.BadInput`, `vector` with
`vector.BadInput`, and `polygon` with `polygon.BadInput`; `wasm` exports translate failures to error codes. Documented
exceptional inputs (such as NaN coordinates in `utm`, `raster` and `morphology`, or `edt` with
non-finite cell sizes) follow each kernel's doc comment.

**No aliasing.** An output slice passed to a `wasm` export must not overlap any other slice passed to the same call, so
no call may work in place. The compiler's entry wrapper refuses such a call before the kernel runs: the WebAssembly
build traps (`unreachable`), and the native C library returns 0 and records the trap (`blood_last_trap_code()` is
nonzero). 0 is also the success code of most exports, so native callers must keep their buffers separate or check the
trap code.

| Package | What it does | Checked against |
| --- | --- | --- |
| `raster` | Exact Euclidean distance transform with nearest-cell indices, 8-connected labels, per-label sizes/bounds and sums, box mean (single or double precision), Gaussian blur, bilinear sampling, percentiles | SciPy 1.17.1, NumPy 2.4.6 |
| `costpath` | Least-cost path over a cost grid with metric cell sizes; no cell is a barrier | scikit-image 0.26.0 `MCP_Geometric` on the substituted grid (see below) |
| `geotiff` | Reads uncompressed single-band classic TIFF (8/16 bit integer or 32 bit float), tiled or stripped, with sparse tiles as NoData | tifffile 2026.3.3 |
| `geojson` | Burns (Multi)Polygons into a grid without building a tree | Shapely 2.2.0 |
| `polygon` | Point-in-polygon location, covered line length and scan-line covered area against polygons with even-odd holes, plus exact orientation | Shapely 2.2.0 |
| `utm` | WGS84 longitude/latitude to and from UTM metres, plus zone lookup | PROJ through pyproj 3.7.2; zone lookup hand-worked |
| `draw` | Integer-pixel polygon and line fill with Pillow's exact rules | Pillow 13.0.0 |
| `morphology` | Binary dilate, erode, open, close and fill holes; rectangular min/max and grey opening | SciPy 1.17.1 |
| `skeleton` | Binary-mask thinning to one-cell-wide lines | scikit-image 0.26.0 |
| `outline` | Polygon rings around the nonzero cells of a mask, with holes and islands | Shapely 2.2.0 |
| `vector` | Nearest line, nearest point of a point set, principal axis and 2x2 eigenvectors, Douglas-Peucker simplification and minimum-area rotated rectangle over coordinate slices | Shapely 2.2.0 (nearest line and rectangle 1e-9, simplify 1e-12), NumPy 2.4.6 (eigh2 and principal_axis 1e-12 relative), SciPy 1.17.1 (`cKDTree` distances) |
| `wasm` | WebAssembly exports for all of the above | |

`geotiff` decodes one sample per pixel: 8 or 16 bit unsigned or signed integers and 32 bit IEEE floats. Other
sample types fail with `BadTiff.UnsupportedFormat` and multi-sample files (such as RGB or an alpha band) with
`BadTiff.UnsupportedSamples`; the `wasm` codes are 18 and 19.

`geotiff.Tiff.position` distinguishes missing placement (`.Missing`), a north-up placement including one at
`(0, 0)` (`.NorthUp`), and a rotated/sheared/degenerate ModelTransformation (`.NotNorthUp`). Both
ModelTransformation (34264) and PixelScale+Tiepoint (including a tiepoint away from pixel 0,0) are read;
ModelTransformation wins when both are present, and a file without a position still opens. PixelIsPoint versus
PixelIsArea (`GTRasterTypeGeoKey`) is not interpreted: all files are treated as PixelIsArea. `geo_tiff_info` keeps the
meanings of its first seven entries and writes the state to an eighth entry when the caller supplies one (0 missing,
1 north-up, 2 not north-up).

## Use a package

Each package is separate. There is no registry, so you add one from a Git tag. Nothing is tagged yet; from `v0.1.0` on:

```sh
blood pkg add github:zrayburn/geo-blood@v0.1.0 --path pkg/raster --name raster
```

```blood
// How far is each cell from the nearest zero, with 30 m rows and 20 m columns?
let mask: Vec<u8> = [1u8, 1, 0, 1, 1, 1]
let dist: Vec<f64> = Vec.filled(6, 0.0f64)
let nearest: Vec<u32> = Vec.filled(6, 0u32)
raster.edt(mask, 2, 3, 30.0, 20.0, mut dist, mut nearest)?
```

`edt`, `label8`, `label_regions`, `label_sum`, `uniform_filter`, `uniform_filter_f64`, `gaussian_filter` and `bilinear` fail with `raster.BadShape` when a buffer's
length is not `rows * cols` (or `count` for label outputs), `rows * cols` overflows or exceeds `u32.MAX`, or a required size is out of range;
empty grids with empty buffers return at once. With no zero cell, `edt` writes `+inf` distances and `raster.NONE`
indices where SciPy 1.17.1 returns distances to an implicit cell at row -1, column 0.

Both box means match `scipy.ndimage.uniform_filter(z, size=(size_y, size_x), mode="nearest")`, and differ in the
type of `z` they match. `uniform_filter` stores each pass as single precision, although its buffers are `f64`: it
equals SciPy on a `float32` array, carries about 7 significant digits (a UTM northing near 4.4e6 is only good to
0.5 m) and overflows beyond the `f32` range. `uniform_filter_f64` equals SciPy on a `float64` array;
use it for coordinates, large sums and other double-precision data. Their WebAssembly exports are `geo_uniform`
and `geo_uniform_f64`. Neither filters an axis of size 1, as in SciPy; `uniform_filter` still rounds the values to
`f32`.

`gaussian_filter` takes an explicit `raster.Border.Reflect` or `raster.Border.Nearest` and matches
`scipy.ndimage.gaussian_filter` with `mode="reflect"` or `mode="nearest"` at its default `truncate=4.0`,
including kernels wider than the grid and one-row or one-column grids; the `geo_gaussian` WebAssembly export
takes the border as `0` for reflect or `1` for nearest. `bilinear` matches
`scipy.ndimage.map_coordinates(..., order=1)` at its default constant mode (`cval=0.0`), and
`percentile`/`percentiles` match `numpy.percentile(..., method="linear")`. Recorded cases match within `1e-9`
absolute for Gaussian blur and bilinear sampling, and `1e-12` absolute for percentiles. A sigma at or below
`1e-15` skips its axis; a Gaussian radius `int(4 * sigma + 0.5)` above `raster.MAX_GAUSSIAN_RADIUS` (`1 << 20` =
1,048,576 cells, a sigma of about 262,144), negative or non-finite sigmas, a percentile `q` outside `0..=100`, and an empty percentile
sample fail with `raster.BadShape`. Any NaN in percentile input returns NaN like `numpy.percentile` (not
`nanpercentile`), and bilinear uses SciPy's constant border (`0.0` outside the grid or for non-finite
coordinates, like `cval`; clamping coordinates first gives SciPy's `mode="nearest"`), while NaN or infinite cells
propagate through zero-weight corners as NaN.

`label_regions` and `label_sum` take the `i32` labels written by `label8` (row-major, north row first) plus the
label `count` and write one entry per label `1..=count` into caller buffers; label `0` is background and ignored.
`label_regions` writes `raster.Region` entries with cell count and zero-based half-open bounds
`first_row..end_row` and `first_col..end_col` (ends exclusive, matching `scipy.ndimage.find_objects` and
`np.bincount`); a label with no cells has `raster.Region.empty()`, cells `0` and all bounds `0`. `label_sum`
writes each label's value sum (`0.0` for a missing label), and a NaN in `values` makes only that label's sum NaN,
matching `scipy.ndimage.sum`. Both reset all of `out` before scanning, so a failure never leaves an old entry, scan once in
`O(rows * cols + count)` and fail with
`raster.BadShape.LabelOutOfRange { cell, label, count }` when a label is below `0` or above `count`, naming the
flat cell `cell = row * cols + col`. Their `geo_label_regions` and `geo_label_sum` WebAssembly exports return `0`
on success and `1` on failure; `geo_label_regions` writes five `u64`s per label (`cells`, `first_row`, `end_row`,
`first_col`, `end_col`).

Reading a window of a large GeoTIFF without loading the whole file: the caller fetches the header
prefix, then only the byte ranges of the tiles the window touches.

```blood
// `head` is the first bytes of the file; fetch more if open_prefix asks.
let opened = try { geotiff.Tiff.open_prefix(head)? } catch { e => return }
match opened {
    .NeedMore { bytes } => { /* fetch at least `bytes` bytes and retry */ }
    .Ready(t) => {
        let tiles = t.window_tiles(head, row, col, rows, cols)?
        let out: Vec<f32> = Vec.filled(rows * cols, 0.0f32)
        for tile in tiles {
            if tile.sparse {
                t.decode_tile(tile, [], row, col, rows, cols, -9999.0, mut out)?
            } else {
                // fetch file[tile.offset .. tile.offset + tile.length] into `bytes`
                t.decode_tile(tile, bytes, row, col, rows, cols, -9999.0, mut out)?
            }
        }
    }
}
```

`geojson.geojson_mask` requires a FeatureCollection, burns only Polygon and MultiPolygon features (other geometry types are skipped), treats a cell centre exactly on a ring edge or vertex as outside, and implicitly closes unclosed rings. It fails with `geojson.Error` when `out` does not match the grid, grid bounds or spans are non-finite or not increasing west-to-east and south-to-north, a ring has fewer than three positions, the root is not a FeatureCollection, or `rows * cols` overflows; malformed JSON still fails `std.json.Bad`.

`polygon.Polygons.build(coords, rings, polygons)` checks flat coordinates, ring starts and polygon starts once so repeated queries can ask whether a point is outside, on a polygon edge, or inside a polygon, and how much of a line or polygon lies inside the set. Each polygon's edges are stored in consecutive runs, and detailed polygons group those runs into a small hierarchy of boxes so point and segment queries skip far-away runs in groups; small polygons scan runs directly. Within one polygon rings combine even-odd, so holes subtract; separate polygons combine as a union and may overlap or touch. Inside wins over edge, then the lowest polygon index wins, and a point on a border shared by two polygons is an edge of the lowest such polygon even though it lies inside their union. Unclosed rings close implicitly and edges are decided with the public `polygon.orient` (exact for finite coordinates within its documented magnitude range), which `geojson` also uses.

`Polygons.covered_length(line)` returns `(covered, total)` line lengths in caller units. Each segment is cut at polygon-edge crossings, collinear overlap ends and vertices within rounding of it (a few units in the last place of its largest coordinates), an edge with both ends that close which its line touches or crosses covers the overlap, and each piece is tested at two interior points with `locate` (a third point decides if they disagree); a piece on an edge counts as covered, overlapping cover polygons count once, and `covered` is clamped to `0..=total`. Empty or zero-length lines give `(0, 0)`. `Polygons.covered_area(coords, rings, scan_lines)` returns `(covered, total)` areas for one polygon with even-odd holes by summing equal-height horizontal scan-line slabs at their midpoint y, measuring covered and total widths from plain edge crossings; `Polygons.covered_area_polygon(target, polygon, scan_lines)` measures one polygon from an already-built target index. The error is first-order in the slab height, of order `height * (sum |dx|) / scan_lines`; 256 scan lines are within 1% of the polygon area in the recorded cases. Empty targets give `(0, 0)`. Coverage coordinates must have nonzero magnitudes between `1e-120` and `1e100`, failing with `polygon.BadInput.TooLarge` or `TooSmall`; the area methods also fail on malformed coordinates, rings or `NoScanLines`. Results are only as accurate as moving each input coordinate by a few units in the last place: crossing positions use f64, so near-parallel crossings and sub-ulp slab offsets are inherently uncertain.

The `geo_polygon_locate_batch` WebAssembly export runs many points against one set of polygons, writing 0 outside, 1 edge or 2 inside to `places` and the polygon index to `indices` (`0xffff_ffff` when outside). `polygon.mask(coords, rings, polygons, g, mut out)` and `Polygons.mask(g, mut out)` (with `polygon.Grid`) rasterise polygons into a north-up byte mask, ORing bit 0 for strictly interior cell centres (even-odd holes subtract); `geo_polygon_mask` exposes the flat-slice version. `polygon.MaskBuilder` burns polygons one vertex at a time (`move_to`, `line_to`, `close`, then `fill` per polygon) for callers that stream coordinates; `geojson` uses it, so both packages follow the same edge rules. Invalid grids and output lengths fail with `polygon.GridError`. `geo_polygon_covered_length_batch` runs many polylines (`lines` plus `starts`) against one set of polygons (reusing `polygon.CoverScratch` via `Polygons.covered_length_with`) and writes `covered` and `total` per line; `geo_polygon_covered_area_batch` runs many polygon features (`coords`, `rings`, `polygons`) against one cover set and writes `covered` and `total` per feature for the chosen `scan_lines`.

`outline.trace(mask, rows, cols, mut coords, mut ring_starts, mut polygon_starts)` writes rings along unit cell edges in whole-number `(column, row)` corners, using caller-owned flat buffers; `outline.sizes` reports the exact lengths first, and a short buffer fails with `outline.BadInput.BufferTooSmall` carrying all needed and provided lengths (the `geo_outline` WebAssembly export returns code `2` and writes those lengths into its `sizes` array). Outer rings are counterclockwise with positive area, holes clockwise with negative area, rings are implicitly closed with no repeated or collinear vertices, diagonal corner contacts split polygons and keep holes separate, and polygons are ordered by their first cell in row-major order.

`vector.eigh2(a, b, c)` returns the eigenvalues of `[[a, b], [b, c]]` in ascending order and the
unit eigenvector of the larger one, with the sign `numpy.linalg.eigh` 2.4.6 gives through LAPACK
`dsteqr`/`dlaev2`. `principal_axis(points)` centres flat `[x, y, ...]` points, builds the 2x2
covariance with division by `n`, and returns the centre, axis, both variances in ascending order
and the smallest and largest projection of the centred points on the axis. One point or all-equal
points have zero variances and axis `(0, 1)`. Empty, odd-length or non-finite input fails with
`vector.BadInput`; recorded reference cases match NumPy within `1e-12` relative, including grid
cells and UTM-sized coordinates. The `geo_eigh2` WebAssembly export writes four `f64`s (`small`,
`large`, `axis_x`, `axis_y`) and `geo_principal_axis` writes eight (`center_x`, `center_y`,
`axis_x`, `axis_y`, `variance_small`, `variance_large`, `min_projection`, `max_projection`); both
return `0` on success and `1` on failure.

`costpath.CostGrid.build(cost, rows, cols, sy, sx)` validates and sanitizes a cost grid once so repeated `CostGrid.route(start, end, start_cost, mut path)` calls reuse generation-stamped A* buffers (with an optional per-route `start_cost` override restored before returning); `geo_path_batch` exposes batched routing over one grid.

`costpath` replaces some costs before routing: NaN and infinite cells become ten times the highest positive finite cost
(10 when there is none, clamped to 1..1e12); zero and negative cells are raised to a thousandth of the lowest positive
finite cost (1e-3 when there is none), so they are nearly free; every cost is then clamped to 1e-9..1e12. **`+inf` and
negative cells are not barriers**, unlike in scikit-image: a path between valid endpoints exists whenever its summed
cost fits in `f64` (otherwise the call returns 0), and it may cross them (in a grid of ones, a wall of `+inf` is crossed once going round is costlier than the penalty). A caller who needs
a hard barrier must check the returned path for such cells. A returned path has the same total cost, up to rounding, as
`MCP_Geometric` on the substituted grid; tied routes may differ. This equals `MCP_Geometric` on the raw grid only when
every cost is finite, positive and within 1e-9..1e12.

`vector.Lines.within(x, y, max_distance)` and `vector.Points.within(x, y, max_distance)` short-circuit threshold checks without computing exact nearest distances or projections; `geo_nearest_line_within_batch` and `geo_nearest_point_within_batch` expose batched versions writing `1`/`0` bytes.

`vector.Points.build(points)` builds a reusable nearest-point index over flat `[x, y, ...]` coordinates, and `nearest(x, y)` returns `PointNearest { distance, point }` in the style of `vector.Lines`. Ties always go to the lowest index, whereas `scipy.spatial.cKDTree.query` promises no order for ties. Build fails with `vector.BadInput` for odd, empty, NaN or infinite coordinates; a NaN or infinite query returns distance `NaN` and point 0. Recorded cases match SciPy 1.17.1 `cKDTree` distances within `1e-9`. The WebAssembly batch export `geo_nearest_point_batch` builds the index once for many queries and writes `dist[i]` and `idx[i]` for each.

## Develop

```sh
blood test
blood check && blood lint
```

Library rules are in [AGENTS.md](AGENTS.md). Reference values come from [oracle/](oracle/): small cases recorded from the
Python libraries above.

## Contributing

Issues and pull requests are limited to collaborators for now. Forks are welcome. Problems in the compiler itself belong in
[Blood's issues](https://github.com/anomalyco/blood/issues); it takes reports but not outside pull requests.

MIT licensed. Third-party notices are in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
