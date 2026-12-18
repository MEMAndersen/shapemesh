# Changelog

## [0.4.0] - 2026-12-18

### Changed

- **Breaking:** Require Gmsh 4.12 or later, the first version with the arc API that `Path` sweeps use ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)
- **Breaking:** Make `NodeTable` and `ElementBlock` keep their own read-only copies of the given arrays and raise `ValueError` on malformed arrays ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)

### Added

- Add `shapemesh.embedding` with `segment_polylines()` and `locate_points()` to embed bars and points in host elements, giving per-segment host elements and parametric coordinates ([`#13`](https://github.com/MEMAndersen/shapemesh/pull/13)) (Mads Kruse)

### Fixed

- Fix self-intersecting `Polygon` boundaries being accepted, which could hang the build ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)
- Fix `ExtrudeAlong` failing on a valid `Path` whose segment joints differ within the tolerance ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)
- Fix `BuildError.log` missing most of the Gmsh log, and the label-stripping warning pointing into shapemesh instead of the caller ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)
- Fix a build in an existing Gmsh session leaving another model current, and `MeshSettings` rejecting NumPy integer orders ([`#12`](https://github.com/MEMAndersen/shapemesh/pull/12)) (Mads Kruse)

## [0.3.0] - 2026-11-10

### Added

- Add arbitrary plane orientation to `Circle`, `Disk`, `Ellipse`, and `EllipticalDisk` through `normal` and optional `x_axis` ([`#6`](https://github.com/MEMAndersen/shapemesh/pull/6)) (Mads Kruse)
- Add `Translate` and `Rotate` shape nodes for rigid transformations ([`#7`](https://github.com/MEMAndersen/shapemesh/pull/7)) (Mads Kruse)
- Add `Extrude`, `Revolve`, and `ExtrudeAlong` shape nodes for dimension-raising operations ([`#8`](https://github.com/MEMAndersen/shapemesh/pull/8)) (Mads Kruse)
- Add `CircleArc` and tangent-continuous `Path` guides, including multi-segment `ExtrudeAlong` sweeps ([`#9`](https://github.com/MEMAndersen/shapemesh/pull/9)) (Mads Kruse)
- Add read-only `Polyline.start` and `Polyline.end` endpoint properties ([`#10`](https://github.com/MEMAndersen/shapemesh/pull/10)) (Mads Kruse)

## [0.2.0] - 2026-11-01

### Changed

- **Breaking:** Replace `Mesh.to_numpy()`, `NumpyMesh`, and `NumpyElementBlock` with cached, read-only element-type block views from `Mesh.blocks_by_type()` and group row selection through `Mesh.element_indices_in_group()` and `Mesh.node_indices_in_group()` ([`#4`](https://github.com/MEMAndersen/shapemesh/pull/4)) (Mads Kruse)

### Added

- Add cached node tag lookups through `NodeTable.indices_for()` and `NodeTable.coords_for()`, with contiguous, direct-address, and sorted-search strategies ([`#3`](https://github.com/MEMAndersen/shapemesh/pull/3)) (Mads Kruse)

## [0.1.0] - 2026-10-27

_First release._

### Added

- Add 12 shape primitives and n-ary `Union`, `Intersection`, and `Difference` with operator overloads ([`821888c`](https://github.com/MEMAndersen/shapemesh/commit/821888c), [`f315cf6`](https://github.com/MEMAndersen/shapemesh/commit/f315cf6)) (Mads Kruse)
- Add `build()` with label-preserving physical groups and `MeshSettings` for element size, element order, 2D and 3D algorithms, and advanced Gmsh options ([`821888c`](https://github.com/MEMAndersen/shapemesh/commit/821888c), [`647c5e5`](https://github.com/MEMAndersen/shapemesh/commit/647c5e5)) (Mads Kruse)
- Add MSH 4.1 ASCII I/O and the `Mesh` query and NumPy API ([`41efc2b`](https://github.com/MEMAndersen/shapemesh/commit/41efc2b), [`d02d866`](https://github.com/MEMAndersen/shapemesh/commit/d02d866)) (Mads Kruse)
- Add a typed public API with `py.typed` and a structured exception hierarchy ([`821888c`](https://github.com/MEMAndersen/shapemesh/commit/821888c), [`4e30f0e`](https://github.com/MEMAndersen/shapemesh/commit/4e30f0e)) (Mads Kruse)
- Add 1D, 2D, and 3D examples and documentation for labels, threading, and the Gmsh version policy ([`cde6dc0`](https://github.com/MEMAndersen/shapemesh/commit/cde6dc0), [`413dc02`](https://github.com/MEMAndersen/shapemesh/commit/413dc02)) (Mads Kruse)
- Support Python 3.12 through 3.15 on Linux, macOS, and Windows with Gmsh 4.0 or later ([`4f941e1`](https://github.com/MEMAndersen/shapemesh/commit/4f941e1), [`b605815`](https://github.com/MEMAndersen/shapemesh/commit/b605815)) (Mads Kruse)

[0.4.0]: https://github.com/MEMAndersen/shapemesh/releases/tag/v0.4.0
[0.3.0]: https://github.com/MEMAndersen/shapemesh/releases/tag/v0.3.0
[0.2.0]: https://github.com/MEMAndersen/shapemesh/releases/tag/v0.2.0
[0.1.0]: https://github.com/MEMAndersen/shapemesh/releases/tag/v0.1.0
