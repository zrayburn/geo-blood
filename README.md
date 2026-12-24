# geo-blood

Small geospatial packages for [Blood](https://github.com/anomalyco/blood): grid kernels, least-cost paths, GeoTIFF, GeoJSON
masks and UTM. Pure Blood, no capabilities, no C. They also build to one WebAssembly module with no imports.

**Early.** Blood is pre-alpha, and the interfaces here will change before 1.0. The compiler is pinned to 0.0.21.

**Known problems.** Raster kernels now reject bad shapes with `raster.BadShape` and accept empty grids, but
other packages still have unhandled bad input: malformed TIFFs and out-of-range indices can trap. Fixing that
comes before `v0.1.0`; see the [issues](https://github.com/zrayburn/geo-blood/issues).

| Package | What it does | Checked against |
| --- | --- | --- |
| `raster` | Exact Euclidean distance transform with nearest-cell indices, 8-connected labels, box mean | SciPy 1.17.1 |
| `costpath` | Least-cost path over a cost grid with metric cell sizes | scikit-image 0.26.0 `MCP_Geometric` |
| `geotiff` | Reads uncompressed single-band classic TIFF, tiled or stripped, with sparse tiles as NoData | tifffile 2026.3.3 |
| `geojson` | Burns (Multi)Polygons into a grid in one pass, without building a tree | hand-worked case |
| `utm` | WGS84 longitude/latitude to and from UTM metres, plus zone lookup | PROJ through pyproj 3.7.2; zone lookup hand-worked |
| `draw` | Integer-pixel polygon and line fill with Pillow's exact rules | Pillow 13.0.0 |
| `wasm` | WebAssembly exports for all of the above | |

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

`edt`, `label8` and `uniform_filter` fail with `raster.BadShape` when a buffer's length is not `rows * cols`,
`rows * cols` overflows or exceeds `u32.MAX`, or (for `uniform_filter`) a window size is 0 or exceeds
`u32.MAX`; empty grids with empty buffers return at once. With no zero cell, `edt` writes `+inf` distances and
`raster.NONE` indices where SciPy 1.17.1 returns distances to an implicit cell at row -1, column 0.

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

MIT licensed.
