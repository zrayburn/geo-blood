# Working on geo-blood

A Blood workspace of small geospatial packages, one folder per package in `pkg/`. Run `blood guide` for the language and
`blood guide std` for the standard library. The compiler version is pinned in `workspace.blood`.

## Library rules

- **Pure.** `caps: []` in every package, and no foreign code. Only `pkg/wasm` declares `ffi`.
- **One job per package.** A package must be useful on its own through `blood pkg add`. Depend on a sibling only when the
  alternative is copying real logic.
- **Bad input is an error, not a trap.** Check lengths, dimensions and file offsets, and fail with a typed error that says
  what was wrong.
- **The caller owns the buffers.** Kernels take slices and write into `mut` slices, row-major, north row first. Put units in
  the doc comment.
- **Document every public item:** what it computes, units, ties, and what happens with NaN or an empty grid.
- **Prove claims.** "Matches SciPy" needs recorded cases. `oracle/small_cases.py` writes `reference_tests.blood` from the
  library versions in `oracle/requirements.txt`; change the generator, not its output.
- **No copying without a compatible licence and a notice.** Do not copy code, tables or constants from another
  project unless its licence is compatible with MIT. Record the project, version, what was derived and the full
  licence text in `THIRD-PARTY-NOTICES.md`, and add a short notice to the source file of the affected package.
  Reimplementing a published formula or matching another library's results is not copying.

## Commands

```sh
blood test                  # while you work
blood check && blood lint   # before you commit
blood build wasm.root -o geo.wasm --emit cdylib --target wasm32-unknown-unknown   # needs clang and wasm-ld
```

Tests sit next to the code in `*_tests.blood`.
