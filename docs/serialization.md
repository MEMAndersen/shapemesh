# Saving shapes

`save_shapes` writes a shape graph, and optionally its `MeshSettings`, to JSON.
`load_shapes` reads it back by calling each shape's constructor, so a loaded graph
passes the same validation as one built in code. Gmsh is not needed for either.

```python
from shapemesh import Box, MeshSettings, Sphere, load_shapes, save_shapes

shapes = [Box((0, 0, 0), 1, 1, 1, label="box") - Sphere((1, 1, 1), 0.5)]
save_shapes("model.json", shapes, MeshSettings(element_size=0.1))
shapes, settings = load_shapes("model.json")
```

`shapes_to_dict` and `shapes_from_dict` do the same with plain dicts, for
embedding the graph in a larger document.

## Format

```json
{
  "format": "shapemesh.shapes",
  "format_version": "1.0",
  "nodes": {
    "n1": {"type": "Box", "label": "box", "origin": [0.0, 0.0, 0.0], "dx": 1.0, "dy": 1.0, "dz": 1.0},
    "n2": {"type": "Sphere", "label": null, "center": [1.0, 1.0, 1.0], "radius": 0.5},
    "n3": {"type": "Difference", "label": null, "operands": ["n1", "n2"]}
  },
  "roots": ["n3"],
  "settings": {"element_size": 0.1, "order": 1, "...": "..."}
}
```

- `nodes` is a flat table keyed by id. `save_shapes` numbers the ids `n1`, `n2`, and so on; in
  a hand-edited or GUI-edited file they can be any mix of letters, digits, `_` and `-`.
  Each node has a `type` (the class name) and every
  dataclass field of that shape. Vectors are `[x, y, z]` lists.
- Child shapes (`operand`, `guide`, `source`, `operands`, `segments`) are given by id. The
  `source` of a `Side` can be `null`.
  The order of the nodes does not matter. Missing ids and circles are errors.
- The `part` of a `Side` is `null` or a list with a `[from, to]` pair for each direction, also when
  there is only one: `[[0.2, 0.6]]`. `to` can be `null`. A bare `[0.2, 0.6]` is an error.
- Ids stay valid when nodes are added or removed, so another program can edit the
  document and point into it, e.g. with the JSON Pointer `/nodes/n1/dx`. They are not
  part of a `Shape`: loading drops them, and saving shapes numbers them again.
- Equal shapes are stored once. Shapes are values, so this changes nothing on load.
- `roots` lists the shapes passed to `save_shapes`, in order.
- Operand labels are stored even though `build()` consumes them
  (see [labels](labels.md)), so a round trip is exact: `load(save(s)) == s`.
- `settings` is optional. Algorithms are stored by enum name, `advanced` as
  `[name, value]` pairs.

Any problem on load raises `ShapeFormatError`. Messages name the node, e.g.
`node n3 (Sphere): radius must be positive`.

## Versioning

`format_version` is `MAJOR.MINOR`. A reader accepts the same major version with a
minor version up to its own. Adding an optional field or a new shape type bumps
the minor version; anything an older reader would misread bumps the major version.

| Version | shapemesh | Change |
|---|---|---|
| 1.0 | next release | First version |
