# ShapeMesh v1 — Design Plan

**Status:** Implemented; source of truth for v0.4.0  
**Date:** 2026-10-24  
**Package:** `shapemesh`  
**Source:** Python port of the discontinued Rust `geommesh`

## 1. Purpose

`shapemesh` is a Python geometry and meshing library powered by Gmsh. It provides a small closed set of 0–3D shapes, n-ary booleans, a validated build pipeline, and an entity-level mesh that can be written to and read from Gmsh MSH 4.1 without requiring a live Gmsh session for I/O.

The design keeps the useful part of the Rust pipeline while dropping the Rust FFI layer and its failure modes.

## 2. Goals

- Port the shape primitives (Point, Line, Polyline, Circle, CircleArc, Ellipse, Polygon, Rectangle, Disk, EllipticalDisk, Sphere, Box, Cylinder) and n-ary booleans.
- Compose smooth multi-segment guide paths from lines and circular arcs.
- Validate before touching Gmsh.
- Keep the mesh entity-classified, matching Gmsh's `.msh` model.
- Provide deterministic label → physical group semantics.
- Use the official `gmsh` Python API; no C FFI.
- Serialize to and from MSH 4.1 ASCII, including overlapping physical groups.
- Save and load shape graphs and mesh settings as JSON (see [docs/serialization.md](docs/serialization.md)).
- Serialize builds; document thread safety.
- Provide a strict, typed public API.

## 3. Non-goals (v1)

- Scaling and general affine transformations
- General placement-frame abstraction and arbitrary orientation for `Rectangle`
- Cone, Torus
- Sweeping along sharp guide paths
- Fillet/Chamfer
- STEP import
- Mesh size fields
- meshio
- MSH 2.2 read/write
- Binary MSH
- Mesh mutation methods
- Names for the edges and corners of solids
- Detailed mesh size control (per-shape sizes, min/max bounds, curvature-based refinement)

## 4. Locked decisions

| Area | Decision | Reason |
|---|---|---|
| Name | `shapemesh` | Matches repo; PyPI name free as of 2026-10-24 |
| License | LGPL-3.0-or-later | Copyleft on the library itself; note that the mandatory Gmsh backend is GPL-2.0-or-later, which affects distributed downstream works |
| Python | `>=3.12` | Modern typing and dataclasses |
| Shapes | Frozen dataclasses | Positional geometry, keyword-only label; `kw_only=True` also dodges the default-ordering error |
| Point | 0D shape plus `Vec3` coordinate type | Gmsh 0D entities contain type-15 point elements; avoids label leakage |
| Labels | Merge duplicate `(label, dim)` | Matches Gmsh physical groups and multi-entity groups |
| Overlaps | Fragment remap | A shared fragment entity can belong to multiple label groups |
| Operation labels | Operand labels consumed by booleans, transforms, and extrusions; result label survives | Rust parity for booleans and explicit root semantics for transforms |
| Sides | `Side(operand, name, source=None)` is a shape of its own, found from how the operand was made | Labels, fragment and saving work unchanged; names do not depend on Gmsh tags or on coordinates |
| Build | Required settings; single shape or sequence | Explicitness |
| Mesh | Hybrid; numpy required | Performance; zero-copy views |
| Node model | Global `NodeTable` plus optional entity tags | MSH4 writer needs blocks; global view needs coords |
| Entity topology | `EntityRecord` | MSH4 `$Entities` writer/reader fidelity |
| MSH | 4.1 ASCII only | Overlapping groups require 4.1 |
| Element types | Static curated enum | Only supported fixed-node types; unknown codes tolerated on read |
| Settings copy | Validated `with_` | `dataclasses.replace` re-runs `__post_init__` |
| Algorithms | Separate 2D/3D enums | Gmsh 2D and 3D algorithm tables differ |
| Gmsh session | Process-wide `RLock`; detect existing; finalize only if owned | Thread safety and coexistence |
| Errors | Small hierarchy | Builtin-compatible, low ceremony |
| Tests | Gmsh required | Integration-first |

## 5. Package layout

```text
shapemesh/
├── pyproject.toml
├── COPYING
├── COPYING.LESSER
├── README.md
├── AGENTS.md
├── design-v1.md
├── src/
│   └── shapemesh/
│       ├── __init__.py
│       ├── constants.py
│       ├── shapes.py
│       ├── settings.py
│       ├── mesh.py        # Mesh + MSH 4.1 reader/writer
│       ├── embedding.py   # point location and polyline segmentation in host elements
│       ├── builder.py
│       ├── sides.py       # named sides of shapes
│       ├── shapes_io.py   # JSON save/load of shape graphs
│       └── errors.py
└── tests/
    ├── test_shapes.py
    ├── test_settings.py
    ├── test_mesh_io.py
    ├── test_shapes_io.py
    ├── test_primitives.py
    ├── test_booleans.py
    ├── test_sides.py
    ├── test_transforms.py
    ├── test_extrusions.py
    ├── test_pipeline.py
    └── test_threading.py
```

`__init__.py` re-exports the public API (`Point`, `build`, `Mesh`, `MeshSettings`, the `ShapeMeshError` family, `ElementType`, etc.) via an explicit `__all__`.

If MSH I/O grows too large, split `mesh.py` into `mesh.py` and `msh.py`.

## 6. Public API

### 6.1 Shapes

```python
Point(coord, *, label=None)
Line(start, end, *, label=None)
Polyline(points, *, label=None)             # closed iff points[0] == points[-1]
Polyline.rounded(points, radii, *, segments_per_circle=32, label=None)  # arcs as straight segments
Circle(center, radius, *, normal=(0, 0, 1), label=None)  # 1D curve; any plane
CircleArc(center, start, angle, *, normal=(0, 0, 1), label=None)  # signed sweep
Path(*segments, label=None)                 # variadic or one sequence; Line/CircleArc
Ellipse(center, rx, ry, *, normal=(0, 0, 1), x_axis=None, label=None)
Polygon(points, *, side_names=None, label=None)  # any plane
Rectangle(origin, dx, dy, *, label=None)    # axis-aligned; any constant z
Disk(center, radius, *, normal=(0, 0, 1), label=None)    # 2D filled circle
EllipticalDisk(center, rx, ry, *, normal=(0, 0, 1), x_axis=None, label=None)
Sphere(center, radius, *, label=None)
Box(origin, dx, dy, dz, *, label=None)
Cylinder(start, end, radius, *, label=None) # provisional signature; see §17
Union(*operands, *, label=None)
Intersection(*operands, *, label=None)
Difference(*operands, *, label=None)        # first operand minus union of the rest
Translate(operand, offset, *, label=None)
Rotate(operand, angle, *, pivot=(0, 0, 0), axis=(0, 0, 1), label=None)
Extrude(operand, offset, *, label=None)
Revolve(operand, angle, *, pivot=(0, 0, 0), axis=(0, 0, 1), label=None)
ExtrudeAlong(operand, guide, *, label=None)
Side(operand, name, *, source=None, part=None, label=None)  # one dimension below operand
```

Rules:

- `Vec3Like` accepts `Vec3`, tuple/list, or ndarray of 2–3 floats.
- 2D input pads `z=0`.
- Coordinates must be finite.
- `Circle` and `Disk` accept a nonzero plane `normal`; `Ellipse` and `EllipticalDisk` additionally accept an optional in-plane `x_axis` giving the direction of `rx`.
- The ellipse frame is right-handed: `ry` lies along `normal × x_axis`. With the default normal and automatic x-axis, the public radii retain their original global-x/global-y meanings. The sign of `normal` controls OCC orientation.
- An automatic x-axis is formed by projecting the global coordinate axis least aligned with the normal into the plane. `x_axis=None` remains stored as `None` so changing the normal recomputes the automatic basis.
- Direction vectors use scale-safe normalization. An explicit x-axis must be perpendicular to the normal within `1e-12` after normalization; the small remaining normal component is projected out before realization.
- `CircleArc` sweeps `start` around `center` by a signed `angle` about `normal` using the right-hand rule. The start radial must be perpendicular to `normal`, and `0 < abs(angle) < 2 * math.pi`; use `Circle` for a full circle.
- `Path` is an ordered chain of two or more `Line` or `CircleArc` segments, passed either variadically (``Path(line, arc)``) or as one sequence (``Path([line, arc])``), matching the boolean constructors. Consecutive endpoints must coincide within `1e-7 * scale`, and consecutive tangents must agree within a sine tolerance of `1e-7`. A path whose first start and last end coincide is closed and must also be tangent-continuous at the closure. Segment labels are consumed; the `Path` label applies to every realized curve.
- `Polyline.rounded(points, radii, *, segments_per_circle=32, label=None)` returns a `Polyline` whose corners are replaced by arcs of straight segments, for consumers that only take straight pieces, such as `segment_polylines`. `radii` is one number for every corner or one for each point, with 0 for a sharp corner and at the ends of an open polyline. An arc touches both neighbouring lines and its points lie on the circle, so it is slightly shorter than the true arc. It gets `ceil(angle / (2 * math.pi) * segments_per_circle)` segments. The result is a plain polyline: corners and radii are not kept or saved. Use `CircleArc` and `Path` for exact arcs.
- `Polyline` exposes read-only `start` and `end` properties returning `points[0]` and `points[-1]`; a closed polyline has equal endpoints.
- `Point` is rejected as a vertex coordinate; use `.coord`.
- `label` is keyword-only, non-empty, stripped, at most 127 characters (a defensive cap; MSH 4.1 imposes no such limit), and must not contain quotes or newlines. When stripping changes the label, a `UserWarning` is attributed to the first stack frame outside the shapemesh package, so it points at the caller.
- Shapes are frozen and hashable.
- `a | b`, `a & b`, and `a - b` desugar to binary `Union`, `Intersection`, and `Difference`.
- N-ary booleans use the explicit classes, accepting either variadic shapes or a single sequence (`Union(a, b, c)` or `Union([a, b, c])`).
- Booleans require at least two operands of the same topological dimension.
- An empty boolean result raises `GeometryError`.
- `Difference(a, b, c)` means `a - (b ∪ c)`.
- `Translate` and `Rotate` are unary shape nodes that preserve their operand's dimension. Nested transforms apply inside-out; rotation uses radians and the right-hand rule around a normalized axis.
- `Extrude`, `Revolve`, and `ExtrudeAlong` increase their operand's dimension by one and accept operands of dimension at most 2. `Revolve` uses the same pivot, axis, and right-hand-rule convention as `Rotate`; its angle magnitude is at most `2 * math.pi`. `ExtrudeAlong` accepts either exactly one smooth guide curve or a tangent-continuous `Path`. Multi-curve `Union` and `Polyline` guides, sharp paths, branching, and disconnected guides are rejected; the error points to `Path` for multiple segments. Profile placement and orientation follow OCC pipe semantics.

### 6.2 Build

```python
def build(shapes: Shape | Sequence[Shape], settings: MeshSettings) -> Mesh
```

- `settings` is required; no default.
- A single `Shape` is normalized to a one-element sequence.
- An empty sequence raises `GeometryError`.

### 6.3 Mesh

```python
mesh = Mesh.read_msh(path)
mesh.write_msh(path)
mesh.blocks_by_type()

mesh.physical_group(name, dim)
mesh.physical_groups_named(name)
mesh.elements_in_group(name, dim)
mesh.element_indices_in_group(name, dim)
mesh.node_indices_in_group(name, dim)
mesh.entities(dim=None)
mesh.elements_on_entity(dim, tag)

mesh.num_nodes
mesh.num_elements
mesh.bbox

mesh.nodes
mesh.element_blocks
mesh.groups
mesh.metadata
```

- Public mesh-storage and derived-view arrays are read-only. Node lookup methods return new writable arrays; see §7.4.
- v1 has no mutation methods.
- `physical_group(name)` alone is ambiguous across dimensions; require `dim` or use `physical_groups_named(name)`.
- `elements_in_group(name, dim)` may return the same `ElementBlock` for multiple groups when groups overlap.

### 6.4 Errors

```python
ShapeMeshError(Exception)
├── GeometryError(ShapeMeshError, ValueError)   # invalid shape, empty boolean result
├── LabelError(ShapeMeshError, ValueError)      # invalid or conflicting labels
├── MeshFormatError(ShapeMeshError, ValueError) # corrupt or unsupported MSH
├── ShapeFormatError(ShapeMeshError, ValueError) # corrupt or unsupported saved shapes
└── BuildError(ShapeMeshError, RuntimeError)    # Gmsh failure; carries log text
```

- `BuildError` exposes `log: str`. When shapemesh initializes Gmsh it starts the Gmsh logger for the build, so `log` holds every message plus the last error; in a caller-owned session it holds what the caller's logger recorded plus the last error.
- MSH format problems raise `MeshFormatError`.
- Saved-shape format problems, including shape validation failures on load, raise `ShapeFormatError` naming the node id and type.
- Settings validation raises `ValueError` (from the dataclass `__post_init__`).
- Structured library errors (geometry, label, build, MSH-format) all derive from `ShapeMeshError`; settings validation and writer-side data-consistency checks raise plain `ValueError`.

## 7. Data model

### 7.1 Shape base

```python
type Vec3Like = Vec3 | Sequence[float] | np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    label: str | None = None


@dataclass(frozen=True, slots=True)
class Vec3:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class Point(Shape):
    coord: Vec3


@dataclass(frozen=True, slots=True)
class Line(Shape):
    start: Vec3
    end: Vec3
```

- `kw_only=True` on `Shape` keeps `label` keyword-only *and* lets subclass geometry fields be positional without a default; otherwise the base default field would trigger the "non-default argument follows default argument" dataclass error.
- Subclass geometry fields stay positional: `Line((0, 0, 0), (1, 0, 0), label="edge")`.
- `Vec3Like` includes `np.ndarray` explicitly because ndarray is not a `typing.Sequence`; `str` is a `Sequence` but is rejected at runtime (see §13).
- `__post_init__` normalizes `Vec3Like` via `Vec3.from_any()` and validates.
- `Polyline`/`Polygon` normalize `points` to `tuple[Vec3, ...]` (never a list or ndarray) so shapes stay hashable.
- Each shape exposes a `dimension` class variable/property.
- Booleans use custom `init=False` constructors to accept varargs:

```python
@dataclass(frozen=True, slots=True, init=False)
class Union(Shape):
    operands: tuple[Shape, ...]

    def __init__(
        self,
        *args: Shape,
        label: str | None = None,
        operands: tuple[Shape, ...] | None = None,
    ) -> None:
        if operands is not None:
            if args:
                raise TypeError("operands cannot be supplied both positionally and by keyword")
            args = (operands,)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "operands", _coerce_operands(args))
        self.__post_init__()
```

The keyword-only `operands` path supports `dataclasses.replace`; positional and
keyword operand forms are mutually exclusive.

`Translate` and `Rotate` are frozen, hashable unary dataclass nodes with custom constructors that support `dataclasses.replace`. Each occurrence realizes its operand independently, transforms only those transient OCC entities, and returns the same top-level dimtags. Realization results are not cached or shared, and `occ.copy` is not used.

`Extrude`, `Revolve`, and `ExtrudeAlong` follow the same frozen, hashable node pattern and support `dataclasses.replace`. Each occurrence realizes its operand (and guide) independently, calls one OCC operation, filters the returned entities to the result's top dimension, and removes the now-unused source and guide entities. Operation-local cleanup does not affect other occurrences of the same immutable shape.

`Path` uses the same custom-constructor pattern: it accepts variadic segments or a single sequence, plus a keyword-only `segments` tuple for `dataclasses.replace`. It realizes the segments through shared joint points (each joint sits at the previous segment's end; a closed path reuses its first point) and returns the individual curves; `ExtrudeAlong` builds the transient wire from them. `Path` does not create or track a wire itself.

### 7.2 Labels and physical groups

```python
groups: dict[tuple[str, int], set[tuple[int, int]]] = {}
# ("wall", 2) -> {(2, 17), (2, 18)}
```

- Key is `(label, dim)`.
- Duplicate labels of the same dimension merge into one physical group.
- Different dimensions are separate groups.
- Fragment preserves labels: a shared output entity appears in every group whose input map contains it.
- Boolean, transform, and extrusion operations consume operand (and guide) labels; the operation result's own label survives.
- Labels lost in booleans, transforms, and extrusions disappear silently; this is documented.
- Remap rules after fragment:
  - Work per label.
  - Include all output entities from that label's input map.
  - Filter output entities by the shape's dimension.
  - Dedupe within a label.
  - Never dedupe across labels.
- "Deterministic" (§2) applies to the label → entity-set mapping (names are stable); Gmsh-assigned physical-group tag integers are not guaranteed stable across runs, so tests assert names, not tags.

### 7.2a Named sides

- A `Side` names a part of the boundary by the shape that made it. `docs/sides.md` lists the names and rules.
- A side is realized as geometry of its own, coincident with the boundary, and `fragment` joins the two. Transforms and extrusions are applied to the side as to the shape. For a boolean, the side is intersected with the boundary of the result.
- All sides of one shape are realized together, with a single intersection for each boolean, because each call to Gmsh is slow. If the shape itself is built too, Gmsh gives its boundary and the boolean is not repeated.
- No side depends on Gmsh tags, on the order of faces, or on comparing coordinates, except that the caps of a `Cylinder` are told apart by which end is nearer.
- `part` is measured on the side before cuts. It is applied where the side is made, so it goes through the same transforms and booleans as the whole side.
- `Side.directions` and `Side.point_at` say where a side starts and runs, without Gmsh. The geometry of a part made by a primitive comes from the same layout, so the two agree.
- `build_sides` realizes every side of the shapes next to them and returns the entities of each with the mesh. It adds no physical groups.

### 7.3 Mesh structures

```python
@dataclass(frozen=True, slots=True)
class EntityRecord:
    dim: int
    tag: int
    bbox: tuple[float, float, float, float, float, float]
    boundary: tuple[tuple[int, int], ...] = ()  # signed tags encode orientation


@dataclass(frozen=True, slots=True, eq=False)
class NodeTable:
    tags: np.ndarray  # (N,) int
    coords: np.ndarray  # (N, 3) float
    entity_dim: np.ndarray | None = None  # (N,), -1 if unknown
    entity_tag: np.ndarray | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ElementBlock:
    entity_dim: int
    entity_tag: int
    type: ElementType
    tags: np.ndarray  # (M,) int
    connectivity: np.ndarray  # (M, k), global node tags


class Mesh:
    _nodes: NodeTable
    _elements: tuple[ElementBlock, ...]
    _entities: tuple[EntityRecord, ...]
    _groups: tuple[PhysicalGroup, ...]
    _metadata: MeshMetadata
```

- `PhysicalGroup` is a frozen dataclass:
  - `name: str`
  - `dim: int`
  - `tag: int`
  - `entities: tuple[tuple[int, int], ...]`
- `MeshMetadata` is a frozen dataclass:
  - `dim: int`
  - `msh_version: str = "4.1"`
  - `gmsh_version: str | None = None`
  - `source: str | None = None`
- `num_nodes`, `num_elements`, and `bbox` are derived `Mesh` properties.
- `ElementBlock` keys are `(entity_dim, entity_tag, ElementType)`; duplicate blocks on read are merged.
- `ElementBlock.connectivity` stores global node tags, not zero-based indices.
- All public mesh-storage arrays are set non-writeable and exposed read-only; lookup query results are writable copies.
- `NodeTable`/`ElementBlock` use `eq=False` (and thus `__hash__ = None`): the default dataclass `__eq__` would compare ndarray fields with `==`, raising on ambiguous truth values.
- `EntityRecord.bbox` uses six values even for points; the writer emits three coordinates for dim 0.

### 7.4 Node tag lookup

```python
mesh.nodes.indices_for(tags)
mesh.nodes.coords_for(tags)
```

- Node tags are identifiers, not array indices; neither contiguous nor ordered tags are assumed.
- `indices_for` accepts an integer scalar or an arbitrarily shaped integer array-like. Scalar and 0-D input return a Python `int`; other input returns a writable `np.intp` array with the same shape. Query order and duplicate query tags are preserved.
- `coords_for` follows the same input rules and returns a new writable array with shape `(3,)` for scalar input or `tags.shape + (3,)` otherwise. In particular, an `(M, k)` connectivity query materializes `M * k * 3` coordinate values.
- Non-integer values, including booleans and integral-valued floats, raise `TypeError`. Empty queries return empty arrays with the appropriate shape. Missing, negative, and out-of-range tags raise `KeyError` listing up to five missing tags. There is no missing-tag ignore mode.
- Lookup is built lazily on first use and cached on `NodeTable`; `Mesh` adds no wrappers. Concurrent cache construction is a benign race because all results are identical.
- `NodeTable.__post_init__` and `ElementBlock.__post_init__` take read-only copies of their arrays (the caller's arrays are left untouched and later writes through a view base cannot leak in) and validate shapes: node `tags` are 1D integers, `coords` is `(N, 3)`, classification arrays are `(N,)`, and element `connectivity` is `(M, k)` with `k` matching the element type when it is known. Violations raise `ValueError`.
- `read_msh()` validates node-tag uniqueness immediately and raises `MeshFormatError`. A manually constructed `NodeTable` detects duplicates while building its first lookup and raises `ValueError`.
- The cached strategy is selected in this order:
  1. **Contiguous:** empty tags or strictly ascending tags with unit stride. Lookup is `tag - first_tag`; no auxiliary arrays are cached.
  2. **Direct address:** non-negative tags with `range_size <= 4 * N` and an index allocation of at most 64 MiB. The table is offset by `min_tag`, filled with `-1` for gaps, and uses `int32` rows when `N < 2**31` and `int64` otherwise. Lookup is O(1).
  3. **Sorted search:** all other layouts. Already ascending tags are reused directly; otherwise an `argsort` permutation and sorted copy are cached. Lookup uses `searchsorted` and verifies the tag, costing O(log N) per query.
- Array results are writable because they are new query results, not views of immutable mesh storage. Cached lookup arrays remain private and read-only.
- `ElementBlock.connectivity` semantics and writer-side dangling-tag validation are unchanged.

### 7.5 Flat element-type views and group selection

```python
@dataclass(frozen=True, slots=True)
class BlockSlice:
    entity_dim: int
    entity_tag: int
    start: int
    stop: int


@dataclass(frozen=True, slots=True, eq=False)
class TypeBlockView:
    type: ElementType
    connectivity: np.ndarray  # (M, k), 0-based node row indices
    element_tags: np.ndarray  # (M,), original element tags
    slices: tuple[BlockSlice, ...]
```

- `Mesh.blocks_by_type()` returns a read-only `Mapping[ElementType, TypeBlockView]`, built lazily and cached on `Mesh`. Only present types are included, including types whose blocks are all empty. Concurrent first calls may build duplicate but identical views.
- Construction groups `ElementBlock`s by type, concatenates each type's connectivity once, and resolves tags with `NodeTable.indices_for`. Connectivity uses `int32` when `N < 2**31` and `int64` otherwise. A missing node tag raises `ValueError`.
- `element_tags` shares storage with a single source block and is concatenated once for multiple blocks. All arrays in the view are read-only.
- `slices` follows source-block order within each type. Its cumulative `start`/`stop` ranges align with both flat arrays and cover every element exactly once, retaining entity association without reproducing topology in a parallel mesh model.
- Node tags and coordinates remain on `Mesh`: `mesh.nodes.tags[view.connectivity]` and `mesh.nodes.coords[view.connectivity]`.
- `Mesh.element_indices_in_group(name, dim)` returns a read-only mapping from present types with blocks on the group's entities to read-only `np.intp` row arrays. A matching empty block produces an empty array; no matching blocks produce an empty mapping.
- `Mesh.node_indices_in_group(name, dim)` returns unique, sorted, read-only `np.intp` node rows referenced by the group's elements. Both helpers raise `KeyError` for unknown groups and preserve overlapping groups because selection is entity-based.
- First construction is linear in the number of elements and performs one connectivity and, when needed, one element-tag concatenation per type. Cached `blocks_by_type()` calls and their mappings require no further element-block concatenation. Group helpers reuse these cached views; node selection additionally pays for the final uniqueness pass.
- **Breaking in 0.2.0:** `Mesh.to_numpy`, `NumpyMesh`, and `NumpyElementBlock` are removed without a deprecation shim. `TypeBlockView` and `BlockSlice` replace the useful numerical projection while `Mesh` remains the canonical model.

### 7.5a Embedding in host elements

```python
segments = segment_polylines(mesh, polylines, hosts=None, tol=1e-9)
located = locate_points(mesh, points, hosts=None, tol=1e-9)
```

- Embeds geometry that is not part of the mesh, such as reinforcement bars, into host elements. Pure numpy; no Gmsh session and no file format change. Results are computed on demand and not stored on `Mesh`.
- `polylines` takes `Line` and `Polyline` shapes (their labels are kept in `Segments.labels`; the shapes are not meshed unless also passed to `build`) or point arrays. Other curves raise `TypeError`; discretise them first.
- `hosts` is a physical group name or a sequence of names (each at the group's highest dimension), or a mapping from element types to rows of `blocks_by_type()`; the default is every supported element of the highest dimension. Supported hosts: `TRI3/6`, `QUAD4/8/9`, `TET4/10`, `HEX8/20/27`. Hosts are straight-sided: only corner nodes are used.
- Three views of one result, all derived from flat arrays and the mesh the result keeps a reference to:
  - Objects for reading: `segments[i]` (and iteration, `segments.of_polyline(index or label)`) is a `Segment` with `polyline`, `label`, `piece`, `t`, `start`, `end`, `length`, `shared`, `outside`, and `hosts`, a tuple of `SegmentHost(type, row, tag, connectivity, xi_start, xi_end)`. `located[i]` is a tuple of `PointHost(type, row, tag, connectivity, xi)`. `xi` has as many components as the host has dimensions.
  - Tables per element type for vectorized code: `segments.by_type()` gives a read-only `{ElementType: SegmentHostTable}` with one row per (segment, host) pair (`segment`, `rows`, `element_tags`, `connectivity`, `xi (n, 2, dim)`, `points`, `lengths`); `located.by_type()` gives `PointHostTable`s. Like `Mesh.blocks_by_type`.
  - Flat arrays: `Segments` lists, per segment, its polyline, piece, piece parameters, end points, and a variable-length host list (`host_offsets`, `host_types`, `host_rows`, `host_xi` padded to three components). A segment along a shared element boundary lists every element sharing it (`shared`); a part outside every host has no host (`outside`). Zero-length touches of an edge or vertex produce no segment. `PointHosts` is the same for points.
- Parametric coordinates use the Gmsh reference elements, padded to three components. Simplices are exact; quadrilaterals and hexahedra use a Gauss-Newton inversion of the bilinear or trilinear corner map.
- Algorithm: host elements become affine sub-simplex constraints (quadrilaterals as two triangles, hexahedra as six tetrahedra around a diagonal, exact for planar faces; triangles add two bounds on the distance from their plane). Elements are binned in a uniform cell grid (cell size half the median element box). Each polyline piece visits only the cells it crosses, in order; an element is tested once per piece (in the first visited cell inside its box), prefiltered by a line-box slab test, and clipped exactly. The tolerance only decides lines parallel to a boundary, so neighbouring elements meet at the same parameter.
- `benchmarks/embedding.py`: 10,000 diagonal three-point bars in a unit cube of 1,014,082 `TET10` give 2,286,029 segments in about 36 s (meshing takes about 76 s); 36,447 `TET10` take about 7 s. Possible speedups if needed: a compiled kernel (e.g. numba) for the per-pair work, or an R-tree for strongly graded meshes.

### 7.6 Element types

`ElementType` is a static, hand-curated `IntEnum` listing only the fixed-node element types `shapemesh` supports. It is *not* auto-generated from `getElementProperties`: a mechanical dump would include variable-node types (Polygon 34, Polyhedron 35, `num_nodes == 0`) that cannot fit the fixed-width `(M, k)` connectivity.

Common members:

| Code | Type | Nodes | Dim |
|---:|---|---:|---:|
| 15 | Point1 | 1 | 0 |
| 1 | Line2 | 2 | 1 |
| 8 | Line3 | 3 | 1 |
| 2 | Tri3 | 3 | 2 |
| 9 | Tri6 | 6 | 2 |
| 3 | Quad4 | 4 | 2 |
| 10 | Quad9 | 9 | 2 |
| 16 | Quad8 | 8 | 2 |
| 4 | Tet4 | 4 | 3 |
| 11 | Tet10 | 10 | 3 |
| 5 | Hex8 | 8 | 3 |
| 12 | Hex27 | 27 | 3 |
| 17 | Hex20 | 20 | 3 |
| 6 | Prism6 | 6 | 3 |
| 13 | Prism18 | 18 | 3 |
| 18 | Prism15 | 15 | 3 |
| 7 | Pyramid5 | 5 | 3 |
| 14 | Pyramid14 | 14 | 3 |
| 19 | Pyramid13 | 13 | 3 |

The table includes the higher-order fixed-node types (e.g. 92 = Hexahedron 64, 93 = Hexahedron 125). Variable-node types (Polygon/Polyhedron) are excluded. Unknown type codes are tolerated on read (see §9.3) but rejected by the writer and the `ElementType`-keyed API. A Gmsh update that introduces a new type requires a library update to the enum.

### 7.7 Settings

```python
@dataclass(frozen=True, slots=True)
class MeshSettings:
    element_size: float | None = None   # per-point size (mesh.setSize)
    order: int = 1                                # 1..5
    optimize: bool = True
    verbose: bool = False  # show Gmsh terminal output (silenced by default)
    algorithm_2d: Algorithm2D | None = None
    algorithm_3d: Algorithm3D | None = None
    advanced: tuple[tuple[str, float | int | str], ...] = ()

    def __post_init__(self) -> None:
        # validate ranges/types; raise ValueError on violation

    def with_(self, **changes: object) -> MeshSettings:
        return dataclasses.replace(self, **changes)  # re-runs __post_init__
```

- `MeshSettings` is a plain frozen dataclass, not a pydantic model: the generated `__init__` rejects unknown kwargs (the `extra="forbid"` equivalent), and there is no coercion (e.g. `order="3"` raises `ValueError` from `__post_init__`), matching the strict-typed goal. `with_` uses `dataclasses.replace`, which re-runs `__post_init__`.

Algorithm enums follow Gmsh 4.15.2:

| 2D `Mesh.Algorithm` | Value |
|---|---:|
| MeshAdapt | 1 |
| Automatic | 2 |
| Initial mesh only | 3 |
| Delaunay | 5 |
| Frontal-Delaunay | 6 |
| BAMG | 7 |
| Frontal-Delaunay for Quads | 8 |
| Packing of Parallelograms | 9 |
| Quasi-structured Quad | 11 |

| 3D `Mesh.Algorithm3D` | Value |
|---|---:|
| Delaunay | 1 |
| Initial mesh only | 3 |
| Frontal | 4 |
| MMG3D | 7 |
| R-tree | 9 |
| HXT | 10 |

- For a 2D model, only `algorithm_2d` applies.
- For a 3D model, both `algorithm_2d` and `algorithm_3d` apply.
- `None` leaves the Gmsh default.

## 8. Build pipeline

```text
validate shapes, labels, booleans
acquire process-wide RLock
initialize gmsh if needed
new model; apply settings
realize shapes/booleans/sides -> live entities + (label, dim) -> [dimtags]
occ.synchronize()
if len(live) > 1: fragment(live, []) -> remap labels, filter by dim
occ.synchronize()
add one physical group per (label, dim)
generate(max(model_dim, 1))
read EntityRecords, NodeTable, ElementBlocks, PhysicalGroups, metadata
capture logs; clear model; finalize only if we initialized
release lock
```

### 8.1 Shape realization

| Shape | OCC realization | Tracked dimension |
|---|---|---|
| Point | `occ.addPoint` | 0 |
| Line | `occ.addLine` | 1 |
| Polyline | points + individual `occ.addLine` edges | 1 |
| Path | segment curves through shared joint points; no wire | 1 |
| Circle | `occ.addCircle` (r, normal + automatic in-plane axis) | 1 |
| CircleArc | `occ.addCircleArc` (start, transient midpoint, end; `center=False`) | 1 |
| Ellipse | `occ.addEllipse` (major/minor radii + oriented local major axis) | 1 |
| Polygon | points + lines + `occ.addCurveLoop` + `occ.addPlaneSurface` | 2 |
| Rectangle | `occ.addRectangle` | 2 |
| Disk | `occ.addDisk` (r, r, normal + automatic in-plane axis) | 2 |
| EllipticalDisk | `occ.addDisk` (major/minor radii + oriented local major axis) | 2 |
| Sphere | `occ.addSphere` | 3 |
| Box | `occ.addBox` | 3 |
| Cylinder | `occ.addCylinder` | 3 |
| Translate | operand realization + `occ.translate` | operand dimension |
| Rotate | operand realization + `occ.rotate` | operand dimension |
| Extrude | operand realization + `occ.extrude` | operand dimension + 1 |
| Revolve | operand realization + `occ.revolve` | operand dimension + 1 |
| ExtrudeAlong | profile realization + guide realization + transient `occ.addWire` + `occ.addPipe` | operand dimension + 1 |

Notes:

- `addWire` and `addCurveLoop` are topology containers, not model entities. They are never tracked as meshable shapes.
- A `Polyline` labels its individual edges.
- `Ellipse` and `EllipticalDisk` keep `rx` on the public local x-axis and `ry` on the local y-axis. OCC requires the major radius first, so `rx < ry` swaps the OCC radii and uses the local y-axis as OCC's x-axis.
- Transforms pass the operand's complete top-dimensional dimtag list to one OCC call, preserving shared topology across multi-entity operands. OCC may replace lower-dimensional boundary tags during a transform, so realization never caches those tags; final entity records are read after all operations.
- Extrusions filter the OCC result to the target top dimension. `occ.extrude`, `occ.revolve`, and `occ.addPipe` also return caps, lateral faces, and other lower-dimensional entities; these are not tracked as the operation result.
- After extrusion, the transient source is removed recursively. `ExtrudeAlong` also removes its guide. This cleanup is operation-local: it never deletes other independently realized occurrences or unrelated lower-dimensional shapes.
- `ExtrudeAlong` passes a transient `addWire` container to `occ.addPipe`. A guide may realize as exactly one smooth curve or as a tangent-continuous `Path`. Lines, circles, ellipses, circular arcs, and revolution-generated arcs are supported as single curves. Multi-curve `Union`/`Polyline` guides, sharp corners, branching, disconnected curves, and unsuitable profile placement are unsupported; OCC may otherwise return partial or degenerate geometry instead of raising. `Path` validates connectivity and tangency before Gmsh, and realizes consecutive segments through one shared OCC point per joint, so endpoints that only match within the connectivity tolerance still form a connected wire.
- `CircleArc` realizes through a transient midpoint point, which is removed immediately. This makes major arcs (up to but excluding a full turn) unambiguous.
- `Path` realizes its segments through shared joint points and returns the individual curves; `ExtrudeAlong` assembles them into the transient wire.
- A `Polygon` labels its surface, not its boundary curves.
- `occ.synchronize()` is still required in Python. The Rust FFI wrapper is dropped, not the Gmsh synchronization call.
- `fragment` is skipped when there are zero or one live entities; the label map is the identity in that case.
- `outDimTagsMap` may include lower-dimensional outputs; filter by the input shape dimension before assigning labels.
- `generate(max(model_dim, 1))` is deliberate: `generate(0)` on a point-only model reports success but emits no elements, whereas `generate(1)` emits the type-15 point elements.

### 8.2 Overlapping groups

Two overlapping blocks with labels `"a"` and `"b"`:

1. `fragment` splits them into three volume pieces.
2. The label map for `"a"` includes the A-only and intersection pieces.
3. The label map for `"b"` includes the B-only and intersection pieces.
4. The intersection piece is written into both physical groups.
5. MSH4 `$Entities` lists both physical tags for that entity.

This is the required overlap mechanism; no multi-label-per-shape API is needed.

## 9. MSH 4.1 I/O

### 9.1 Scope

- Read and write MSH 4.1 ASCII only.
- Reject 2.2, 4.0, binary, partitioned, periodic, ghost, and parametric sections with clear errors.
- `$Entities` is optional on read only when there are no physical names; otherwise its absence is an error.
- `gmsh_version` is `None` when reading, because MSH4 does not store the Gmsh version.

### 9.2 Writer

Section order:

1. `$MeshFormat` — `4.1 0 8`
2. `$PhysicalNames` — one line per group
3. `$Entities` — bbox, boundary entities, all physical tags per entity
4. `$Nodes` — blocks grouped by `(entity_dim, entity_tag)`
5. `$Elements` — blocks grouped by `(entity_dim, entity_tag, element type)`

Rules:

- `$Nodes` uses the 4.1 ordering: all node tags first, then all coordinates.
- Node classification comes from `NodeTable.entity_dim/entity_tag`.
- If classification is absent, reconstruct the lowest-dimensional entity that uses the node from element connectivity.
- Orphan nodes that cannot be classified raise `ValueError`.
- `$Entities` physical tags are derived from `PhysicalGroup` membership.
- A group that references an entity with no `EntityRecord` raises `ValueError`.
- Entity boundary tags come from `EntityRecord.boundary`; build populates them with `gmsh.model.getBoundary(..., oriented=True)`.
- Floats use a round-trip-safe representation.
- Missing `$Entities` is never written: always emit it when entity records exist.

### 9.3 Reader

- Parse `$PhysicalNames`, `$Entities`, `$Nodes`, `$Elements`.
- Build `EntityRecord`, global `NodeTable`, `ElementBlock`, and `PhysicalGroup` collections.
- Merge duplicate element blocks with the same key.
- Validate counts and connectivity widths.
- Unknown element types are tolerated: the `$Elements` block header (`entityDim entityTag elementType numElements`) carries no node width, but each element is one line, so the width is read from the first element line; such blocks are consumed and skipped (with a `UserWarning`) instead of failing. The writer never emits them.
- If `$Entities` is absent and no physical names exist, synthesize entity records from element blocks with empty boundaries.
- If `$PhysicalNames` exists without `$Entities`, raise `MeshFormatError`.
- Set `metadata.source` to the input path and `metadata.msh_version` to `"4.1"`.

### 9.4 Why MSH 2.2 is rejected

MSH2.2 elements carry one physical tag. It cannot represent an entity that belongs to multiple physical groups. Overlapping groups are a requirement, so 2.2 is not a valid v1 format. A future 2.2 export would be lossy for overlaps.

### 9.5 Roundtrip test

Build two overlapping labeled boxes, write 4.1, reopen with Gmsh, then reopen with `Mesh.read_msh`. Verify:

- three volume pieces;
- the intersection piece appears in both groups;
- the overlap entity has two physical tags in `$Entities`;
- element connectivity and group membership survive.

## 10. Settings semantics

- `element_size` sets the target mesh size at every model point via `gmsh.model.mesh.setSize` before meshing. `h` must be positive.
- `order` is `1..5` and accepts any integral type (e.g. `np.int64`), stored as a Python `int`; applied via `gmsh.option.setNumber("Mesh.ElementOrder", order)`
  before `generate`, which is given the model dimension. Setting the option before
  generation is required; `gmsh.model.mesh.setOrder` only changes an existing mesh.
- `optimize=True` calls `optimize("")` for linear meshes and `optimize("HighOrder")`
  for order > 1. High-order optimization is skipped for 0D models.
- `verbose=True` restores Gmsh terminal output, which is silenced by default.
- `algorithm_2d` maps to `Mesh.Algorithm`; `algorithm_3d` maps to `Mesh.Algorithm3D`.
- `advanced` is a tuple of `(option_name, value)` pairs applied after explicit fields. Integer/float values use `gmsh.option.setNumber`; strings use `setString`. Keys that conflict with explicit fields are rejected.
- `with_` merges and revalidates via `dataclasses.replace`, which re-runs `__post_init__`; unknown kwargs raise `TypeError`.

## 11. Errors and diagnostics

- Shape validation raises `GeometryError` or `LabelError`.
- Gmsh call failures raise `BuildError` with the last Gmsh log text.
- Empty boolean results raise `GeometryError`.
- MSH format problems raise `MeshFormatError`.
- Saved-shape format problems, including shape validation failures on load, raise `ShapeFormatError` naming the node id and type.
- Before finalizing Gmsh, capture `gmsh.logger.get()` / `getLastError()` so the log survives cleanup.
- Error messages include the shape index, label, and operation where possible.

## 12. Threading and Gmsh lifecycle

- A process-wide `threading.RLock` wraps the entire build, not just `initialize`/`finalize`.
- `gmsh.isInitialized()` is checked before initialization.
- `shapemesh` finalizes Gmsh only if it initialized it.
- When a build uses an existing Gmsh session, every global option it touches is
  restored during cleanup, including after failures.
- `build()` must be called from the main thread to *initialize* Gmsh: Gmsh installs a SIGINT handler (kept so Ctrl-C stops meshing gracefully), which Python only permits on the main thread. Once Gmsh is initialized on the main thread, worker threads may call `build()` (serialized by the lock).
- A new model is created per build and cleared before release.
- `gmsh` is imported lazily inside `build()`; importing `shapemesh` does not initialize Gmsh.
- Builds serialize. Use multiprocessing for parallel meshing.
- Direct concurrent use of the Gmsh Python API outside `shapemesh` is unsupported and documented as such.

## 13. Validation rules

| Shape | Rules |
|---|---|
| Vec3 | Finite floats; 2D pads `z=0`; reject strings, `Point`, and non-finite values |
| Point | Valid `Vec3` |
| Line | Start ≠ end |
| Polyline | ≥2 points; consecutive points distinct; closed iff first == last; closed form needs ≥3 distinct points |
| `Polyline.rounded` | As `Polyline`; radii finite and ≥0, one for all or one for each point; arcs fit between neighbouring corners; no straight turn back at a rounded corner; integer `segments_per_circle` ≥3 |
| CircleArc | Start ≠ center; finite nonzero `normal`; start radial perpendicular to `normal` within `1e-12`; finite nonzero `angle` with magnitude less than `2 * math.pi` |
| Path | ≥2 `Line`/`CircleArc` segments; consecutive endpoints coincide within `1e-7 * scale`; consecutive tangents align within sine `1e-7`; closed paths also check the closure joint |
| Circle | Radius > 0; finite nonzero `normal` |
| Ellipse | `rx > 0`, `ry > 0`; finite nonzero `normal`; explicit `x_axis` finite, nonzero, and perpendicular to `normal` within `1e-12` |
| Polygon | ≥3 points; all vertices distinct; no repeated final point; consecutive points distinct; non-collinear; planar within `1e-7 * scale`; simple (in the polygon plane, non-adjacent edges do not touch and adjacent edges do not fold back, with area tolerance `1e-7 * scale**2`) |
| Rectangle | `dx > 0`, `dy > 0` |
| Disk | Radius > 0; finite nonzero `normal` |
| EllipticalDisk | `rx > 0`, `ry > 0`; finite nonzero `normal`; explicit `x_axis` finite, nonzero, and perpendicular to `normal` within `1e-12` |
| Sphere | Radius > 0 |
| Box | `dx > 0`, `dy > 0`, `dz > 0` |
| Cylinder | Start ≠ end; radius > 0 |
| Booleans | ≥2 operands; same dimension; non-empty result |
| Translate | One `Shape` operand; valid finite `offset` |
| Rotate | One `Shape` operand; finite `angle`; valid `pivot`; finite nonzero `axis`, normalized scale-safely |
| Extrude | One `Shape` operand of dimension at most 2; finite nonzero `offset` |
| Revolve | One `Shape` operand of dimension at most 2; finite nonzero `angle` with magnitude at most `2 * math.pi`; valid `pivot`; finite nonzero `axis`, normalized scale-safely |
| ExtrudeAlong | One `Shape` operand of dimension at most 2; one 1D `Shape` guide that realizes as exactly one smooth curve or a tangent-continuous `Path` |
| Labels | Non-empty, stripped, ≤127 chars, no quotes/newlines |
| Build | Non-empty shape sequence; required settings |

`scale` for polygon planarity is the bounding-box diagonal of the polygon. Document the tolerance choice.

## 14. Tests

- Port Rust primitives and pipeline tests.
- Every primitive realizes the correct top-dimensional entity/entities and meshes with its group.
- Oriented circle/ellipse/disk tests cover vertical and oblique planes, explicit and automatic in-plane axes, both radius orderings, both normal signs, invalid frames, and scale-safe direction normalization.
- `CircleArc` tests cover positive and negative sweeps, major arcs, arbitrary planes, tangents, full-turn rejection, invalid frames, and `dataclasses.replace`.
- `Path` tests cover variadic and sequence construction, ordered line/arc composition, connectivity, tangent continuity, closed paths and closure validation, invalid segment types, label consumption, and `dataclasses.replace`.
- Union/intersection/difference on overlapping boxes; volume checks.
- Box minus sphere ≈ 0.966.
- Two overlapping boxes fragment into three conformal pieces.
- Nested `(a - b) + c`.
- Transform tests cover all dimensions, arbitrary rotation axes and pivots, nested ordering, transforms around and inside booleans, multi-entity topology, shape reuse, identity operations, label consumption, fragmentation, and invalid inputs.
- Extrusion tests cover all dimension transitions, output filtering, source and guide cleanup, partial and full revolution, negative angles, straight and circular guides, circular arcs (positive, negative, and major), revolution-generated arcs, smooth rebar paths, closed paths, torus volume, multi-entity profiles, boolean composition, label consumption, fragmentation, and invalid inputs. Multi-segment `Polyline` and `Union` guides are rejected explicitly with an error pointing to `Path`.
- Line-in-box mixed-dimension fragment.
- Overlapping-group test described in §8.2.
- Label merge test: same label and dimension produce one group containing both entities.
- Point-only 0D meshing.
- Polyline/Polygon entity-count tests.
- `Polyline.rounded` tests cover open, closed, and spatial polylines, arcs that meet, straight points, segment counts, and invalid radii.
- Empty boolean → `GeometryError`.
- MSH4 roundtrip through Gmsh and through `Mesh.read_msh`.
- Unknown element type tolerance test (reader skips unknown types; writer rejects them).
- Read-only array test.
- Node lookup tests for scalar, empty, 1-D, and `(M, k)` queries; all three strategies; memory thresholds; cache reuse; missing and duplicate tags; strict input types; frozen inputs; and coordinate copy semantics.
- Flat-view tests for sparse tags, multiple and empty blocks, slice and tag alignment, read-only cached views, group selections, overlapping groups, and both built and MSH-read meshes. Cache identity and single-block tag sharing guard against repeated or unnecessary concatenation; §7.5 documents the construction and reuse costs.
- `examples/block_views.py` demonstrates flat element-type views, entity slices, and physical-group element/node row selections.
- `examples/rebar_hook.py` demonstrates one swept rebar solid combining a straight segment, a 90° circular hook, and a tail.
- `examples/embedded_bars.py` demonstrates `segment_polylines` and `locate_points`: labelled `Line` and `Polyline` bars hosted by one group, a bar on shared edges, a bar leaving the hosts, the object and per-type table views with a map-back check, monitoring points, and the same calls on a tetrahedral mesh.
- Embedding tests cover diagonal bars in `TRI6` plates and `TET10` cubes, distorted `QUAD4` and sheared `HEX8` grids, bars along interior edges (every element around the edge is a host), along the boundary, out of plane, leaving the hosts, host subsets, many bars and pieces, point location including mesh vertices, back-mapping of parametric coordinates, hosts by group name, shape input with labels, the object and table views against the flat arrays, and input errors.
- `benchmarks/node_lookup.py` is a manual, non-CI benchmark covering contiguous, unsorted contiguous, mildly sparse, highly sparse, and random-order tags at `1e3`, `1e5`, `1e6`, and `1e7` nodes with scalar and `1`/`1e3`/`1e6`-tag queries. Run the full matrix with `uv run python benchmarks/node_lookup.py` or a small smoke run with `--quick`.
- Main-thread-only build guard (worker thread without Gmsh raises a clear error); worker-thread builds with Gmsh pre-initialized serialize.
- Settings validation and `with_` test.
- `.msh` re-open roundtrip.

## 15. Packaging and tooling

- Build backend: hatchling.
- Environment and lockfile: uv.
- Linting/formatting: ruff.
- Type checking: pyright.
- Tests: pytest.
- Python: `>=3.12`.
- Runtime dependencies: `numpy`, `gmsh>=4.12`.
- Dev dependencies: pytest, ruff, pyright.
- License: LGPL-3.0-or-later, with Gmsh attribution in the README.
- CI matrix: Python 3.12–3.15 on Linux, macOS, Windows; Gmsh 4.15.2, with Ruff,
  Pyright, warnings-as-errors tests, and a distribution build/install gate in
  `.github/workflows/ci.yml`. A `vX.Y.Z` tag runs `.github/workflows/release.yml`,
  which runs CI, publishes the verified distributions to PyPI through trusted
  publishing, and creates the GitHub release.
- Gmsh policy: requires 4.12+ (the first release with `occ.addCircleArc(..., center=False)`); tested with 4.15.2 and, in a separate CI job, 4.12.0. New element types require a `shapemesh` update.
- Version: `0.4.0`.

## 16. Roadmap (not v1)

- Scaling and general affine transformations
- General placement-frame abstraction and arbitrary orientation for `Rectangle`
- Cone, Torus
- Sweeping along sharp guide paths
- Fillet/Chamfer
- STEP import
- Mesh size fields
- MSH2.2 export (lossy for overlapping groups)
- Binary MSH
- meshio bridge
- Mesh mutation: filter/renumber
- Names for the edges and corners of solids
- Detailed mesh size control (per-shape sizes, min/max bounds, curvature-based refinement)

## 17. Open items and assumptions

1. **Cylinder signature** is implemented as `Cylinder(start, end, radius)`, with `axis = end - start`.
2. **Primitive signatures** are implemented as: `Box(origin, dx, dy, dz)`, `Rectangle(origin, dx, dy)`, `Sphere(center, radius)`, `Polyline(points)` with closure inferred; `Circle(center, radius, normal=(0, 0, 1))`, `Ellipse(center, rx, ry, normal=(0, 0, 1), x_axis=None)`, `Disk(center, radius, normal=(0, 0, 1))`, and `EllipticalDisk(center, rx, ry, normal=(0, 0, 1), x_axis=None)`. Direction arguments are keyword-only in the actual constructors.
3. **Boundary orientation**: `EntityRecord.boundary` stores signed tags. Build uses `getBoundary(..., oriented=True)`; the reader preserves signs. If orientation is unknown, empty boundary is allowed.
4. **Meshless entities**: the reader preserves entities even if they have no elements; the writer requires an `EntityRecord` for every entity referenced by a group.
5. **Gmsh version metadata**: `gmsh_version` is available only for builds, not for MSH4 reads.
6. **Label loss in booleans, transforms, and extrusions** is silent and documented.
7. **Static element enum**: only the curated `ElementType` members are supported; unknown type codes are tolerated on read (skipped by reading the per-element node width from the first element line) but rejected by the writer and the `ElementType`-keyed API.
8. **Path scope**: segments are limited to `Line` and `CircleArc`; a `Path` cannot be transformed or contain a full `Circle`. Orient the swept result rather than the guide.

## 18. Next steps

1. Scaffold the repository and packaging.
2. Implement `errors.py`, `shapes.py`, and `settings.py`.
3. Implement `mesh.py` plus MSH 4.1 reader/writer.
4. Implement `builder.py` with the pipeline in §8.
5. Port tests and add overlap/roundtrip tests.
6. Add README, CI, and documentation for labels, thread safety, and the Gmsh version policy.

No implementation code is part of this design phase.
