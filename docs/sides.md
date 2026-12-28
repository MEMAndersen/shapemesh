# Named sides

A `Side` is one named part of a shape's boundary: an edge of an area, a face of a solid or an
end of a curve. It is a shape itself, so you label it and pass it to `build` like any other, and
the matching part of the boundary becomes a physical group.

```python
from shapemesh import Disk, MeshSettings, Rectangle, Side, build

hole = Disk((2, 1), 0.3)
wall = Rectangle((0, 0), 4, 2) - hole
mesh = build(
    [
        wall,
        Side(wall, "y_max", label="top"),
        Side(wall, "edge", source=hole, label="rim"),
    ],
    MeshSettings(element_size=0.1),
)
```

Nothing has to be measured: the sides follow when the wall or the hole changes. A side adds no
elements of a higher dimension, and shapes without a `Side` are meshed as before.

## Names

| Shape | Sides |
|---|---|
| `Rectangle` | `x_min`, `x_max`, `y_min`, `y_max` |
| `Box` | the same, and `z_min`, `z_max` |
| `Polygon` | `edge_0`, `edge_1`, ... or its `side_names` |
| `Disk`, `EllipticalDisk` | `edge` |
| `Cylinder` | `start`, `end`, `side` |
| `Sphere` | `surface` |
| `Line`, `CircleArc`, open `Polyline`, open `Path` | `start`, `end` |
| `Extrude`, `Revolve`, `ExtrudeAlong` | `start`, `end`, and the sides of the operand |
| `Translate`, `Rotate` | the sides of the operand |
| `Difference` | the sides of the first operand |
| `Union`, `Intersection` | none without `source` |

`side_names(shape)` lists them.

- A name says how a shape was made, not where it is. After `Rotate(wall, math.pi)` the side
  `y_max` is at the bottom.
- A side of an operand becomes the side it sweeps: `Side(Extrude(wall, (0, 0, 1)), "y_max")` is
  the face above the edge `y_max`.
- `start` of an extrusion is the operand and `end` is where it ends up. Something swept all the
  way round has neither.
- `edge_i` of a polygon runs from point `i` to the next one, so it changes when a point is added
  before it. Give the edges names to avoid that. An entry can be `None`:
  `Polygon(points, side_names=["foot", None, "back"])`.

## Source

`source` is the shape that a side comes from, when that is not the operand itself. It gives access
to the sides of the shapes in a `Union` or `Intersection`, the sides that a cut made, and names
that an extrusion uses itself. A source is found by value. If the
shape holds several equal ones, the one nested least deeply is used, or all of them if they are
equally deep. To get another one, use something around it that differs, such as its `Translate`.

## What booleans do to a side

After a boolean operation, a side is what it has in common with the boundary of the result.

- A side that is cut into several parts stays one side.
- Where a union joins two sides into one flat face or straight edge, Gmsh normally merges them. A
  labelled side is kept apart, which adds a line or point there.
- A side that is gone raises `GeometryError` in `build`, with the name and label of the side.

Other shapes passed to `build` do not remove a side. Where a column stands on a wall, the wall's
top is divided, and the part under the column belongs to both the wall and the column.

## Part of a side

`part` is a pair `(from, to)`, measured from where the side starts. It follows the side when the
shape is moved or its measures change. `to` can be `None` for the end of the side.

```python
Side(wall, "y_max", part=(1, 2.5), label="load")
```

A face has two directions, and `part` has a pair for each:

| Side | Directions |
|---|---|
| Edge of a `Rectangle` | along x or y, from the lower corner |
| Edge of a `Polygon` | from point `i` to the next one, so it can run down or to the left |
| Face of a `Box` | the two axes of the face, in the order x, y, z |
| `edge` of a `Disk` | angle in radians, from the local x-axis |
| `side` of a `Cylinder` | angle in radians, then length from `start` |
| Edge swept by `Extrude` | along the edge, then along the offset |
| Edge swept by `Revolve` | along the edge, then angle in radians |
| `start` and `end` of a swept `Rectangle` | x, then y, of the rectangle |

- Measures are those of the side before cuts, so a cut does not move a part.
- An angle can start below zero, so a part can go across the start.
- A part that does not fit on the side raises `GeometryError`.
- The other sides, such as the surface of a `Sphere`, the rim of an `EllipticalDisk` and what
  `ExtrudeAlong` sweeps, have no parts. Intersect such a side with a shape of its dimension that
  lies on it.

`side.directions` gives the length of each direction and whether it is an angle, and
`side.point_at(...)` the point at a distance along each:

```python
top = Side(wall, "y_max")
top.directions  # (SideDirection(length=4.0, is_angle=False),)
top.point_at(1)  # Vec3(x=1.0, y=2.0, z=0.0)
```

The side of a hole is measured on the shape that cut it. If a `Cylinder` starts 1 below a slab,
the part inside the slab starts at 1.

## From the mesh to a name

`build_sides` meshes like `build` and returns a `SideMesh`, which holds the entities of every side
of the shapes. `sides_at(dim, tag)` gives the sides of one entity, for example the one under the
cursor in a view. A side that is gone has no entities there and is not an error.

Shapes can touch or overlap, so an entity can have several sides.

## Limits

- Edges and corners of solids have no names. They are where two sides meet.
- An equal shape that is nested deeper, and has nothing around it to name it by, has no names of
  its own.
- `Side` itself has no named sides.
- Finding the sides of a boolean result costs one more boolean operation, whatever the number of
  sides, and one more for each boolean inside another shape. All sides of a wall with 8 openings
  take about 0.1 seconds, and with 40 openings about 2.
