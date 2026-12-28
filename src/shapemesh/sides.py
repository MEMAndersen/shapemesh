# Copyright (C) 2026 Mads Kruse
#
# This file is part of shapemesh.
#
# shapemesh is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# shapemesh is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License
# for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with shapemesh. If not, see <https://www.gnu.org/licenses/>.

"""Named sides: the boundary pieces of a shape, usable as shapes themselves.

A `Side` is the part of a shape's boundary that comes from one named side of a primitive or an
extrusion. Names follow how a shape was made, not where it ends up, so they stay the same when
measures change or the shape is moved.

A side is realized as geometry of its own that coincides with the boundary, and the fragment
step of `build` joins the two. Transforms and extrusions act on a side as they act on the shape.
After a boolean operation a side is what the result's boundary has in common with it, so it can
be split, shortened or gone.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .errors import GeometryError
from .shapes import (
    Box,
    Circle,
    CircleArc,
    Cylinder,
    Difference,
    Disk,
    Ellipse,
    EllipticalDisk,
    Extrude,
    ExtrudeAlong,
    Intersection,
    Line,
    Path,
    Point,
    Polygon,
    Polyline,
    Rectangle,
    Revolve,
    Rotate,
    Shape,
    Sphere,
    Translate,
    Union,
    Vec3,
)

__all__ = ["Side", "side_names", "sides_of"]


@dataclass(frozen=True, slots=True, init=False)
class Side(Shape):
    """A named side of a shape: an edge of an area, a face of a solid or an end of a curve.

    A side is a shape one dimension below its operand. Pass it to `build` together with the
    operand and give it a label, and the matching part of the boundary becomes a physical group.

    Without ``source``, the name is looked up in the operand itself. Transforms and extrusions
    pass names on from their operand, and a `Difference` from its first operand. Name the shape
    a side comes from with ``source`` to reach the others: the shapes joined by a `Union` or
    `Intersection`, and those subtracted by a `Difference`.

    Args:
        operand: The shape that has the side, usually one that is also passed to `build`.
        name: The name of the side; see `side_names`.
        source: The shape inside ``operand`` that the side comes from. If ``operand`` contains
            equal shapes, the side is the one of all of them.
        label: An optional physical-group name.

    Raises:
        GeometryError: If ``operand`` or ``source`` is not a shape, ``source`` is not part of
            ``operand``, or there is no side with that name. If a boolean operation left nothing
            of the side, `build` raises it.
        LabelError: If ``label`` is invalid.

    Examples:
        >>> hole = Disk((2, 1), 0.3)
        >>> wall = Rectangle((0, 0), 4, 2) - hole
        >>> top = Side(wall, "y_max", label="top")
        >>> rim = Side(wall, "edge", source=hole, label="rim")
    """

    operand: Shape
    name: str
    source: Shape | None

    def __init__(
        self,
        operand: Shape,
        name: str,
        *,
        source: Shape | None = None,
        label: str | None = None,
    ) -> None:
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "operand", operand)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "source", source)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.operand, Shape):
            raise GeometryError(
                f"Side operand must be a Shape instance, got {type(self.operand).__name__}"
            )
        origin = self.operand if self.source is None else self.source
        if not isinstance(origin, Shape):
            raise GeometryError(
                f"Side source must be a Shape instance or None, got {type(origin).__name__}"
            )
        if self.source is not None and self.source not in _walk(self.operand):
            raise GeometryError(
                f"the source {type(origin).__name__} is not part of "
                f"the {type(self.operand).__name__}"
            )
        names = side_names(origin)
        if self.name not in names:
            kind = type(origin).__name__
            if names:
                raise GeometryError(
                    f"{kind} has no side {self.name!r}; its sides are {', '.join(names)}"
                )
            if isinstance(origin, (Union, Intersection)):
                raise GeometryError(
                    f"{kind} has no side names of its own; "
                    "pass source to say which of its shapes the side comes from"
                )
            raise GeometryError(f"{kind} has no named sides")
        Shape.__post_init__(self)

    @property
    def dimension(self) -> int:
        """The topological dimension of the side, one below that of the operand."""
        return self.operand.dimension - 1

    def _realize(self, gmsh: Any) -> list[tuple[int, int]]:
        realizer = SideRealizer(gmsh)
        dimtags = realizer.realize(self)
        realizer.close()
        return self._check_left(dimtags)

    def _check_left(self, dimtags: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Return the entities of the side, or raise if there are none."""
        if not dimtags:
            origin = self.operand if self.source is None else self.source
            label = "" if self.label is None else f" (label {self.label!r})"
            raise GeometryError(
                f"nothing is left of the side {self.name!r} of the {type(origin).__name__}{label}"
            )
        return dimtags


def side_names(shape: Shape) -> tuple[str, ...]:
    """Return the names that `Side` accepts for ``shape`` without a ``source``.

    Args:
        shape: The shape to list.

    Returns:
        The names in a fixed order; empty for shapes without named sides.

    Raises:
        GeometryError: If ``shape`` is not a shape.
    """
    if not isinstance(shape, Shape):
        raise GeometryError(f"expected a Shape instance, got {type(shape).__name__}")
    inner = _default_operand(shape)
    inherited = () if inner is None else side_names(inner)
    return tuple(dict.fromkeys(_own_names(shape) + inherited))


def sides_of(shape: Shape) -> tuple[Side, ...]:
    """Return every named side of ``shape``, including those from shapes inside it.

    Args:
        shape: The shape to list.

    Returns:
        The sides, without labels. ``source`` is only set where it is needed. Some can turn out
        to be gone when the shape is built, for instance if a cut removed them.

    Raises:
        GeometryError: If ``shape`` is not a shape.
    """
    side_names(shape)
    return tuple(dict.fromkeys(_sides_in(shape, shape, shape, frozenset())))


def _sides_in(root: Shape, shape: Shape, head: Shape, hidden: frozenset[str]) -> Iterator[Side]:
    """Sides of ``root`` made by ``shape`` and the shapes inside it.

    ``head`` is the outermost shape that passes names on from ``shape``, except the ``hidden``
    ones, which a shape in between uses itself.
    """
    own = _own_names(shape)
    for name in own:
        source = shape if name in hidden else head
        yield Side(root, name, source=None if source is root else source)
    inner = _default_operand(shape)
    for operand in _operands(shape):
        if operand is inner:
            yield from _sides_in(root, operand, head, hidden | set(own))
        else:
            yield from _sides_in(root, operand, operand, frozenset())


# -- names --------------------------------------------------------------------


def _own_names(shape: Shape) -> tuple[str, ...]:
    """Names of the sides that the shape itself makes, without those of its operands."""
    match shape:
        case Rectangle():
            return ("x_min", "x_max", "y_min", "y_max")
        case Box():
            return ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
        case Polygon(points=points, side_names=names):
            given = names or (None,) * len(points)
            return tuple(
                f"edge_{index}" if name is None else name for index, name in enumerate(given)
            )
        case Disk() | EllipticalDisk():
            return ("edge",)
        case Cylinder():
            return ("start", "end", "side")
        case Sphere():
            return ("surface",)
        case Line() | CircleArc():
            return ("start", "end")
        case Polyline(closed=closed) | Path(closed=closed):
            return () if closed else ("start", "end")
        case Extrude():
            return ("start", "end")
        case Revolve(angle=angle):
            return () if _full_turn(angle) else ("start", "end")
        case ExtrudeAlong(guide=guide):
            return () if _closed_curve(guide) else ("start", "end")
        case _:
            return ()


def _full_turn(angle: float) -> bool:
    return math.isclose(abs(angle), 2.0 * math.pi)


def _closed_curve(shape: Shape) -> bool:
    match shape:
        case Circle() | Ellipse():
            return True
        case Path(closed=closed):
            return closed
        case Revolve(angle=angle):
            return _full_turn(angle)
        case Translate(operand=operand) | Rotate(operand=operand):
            return _closed_curve(operand)
        case _:
            return False


def _operands(shape: Shape) -> tuple[Shape, ...]:
    """The shapes whose sides can be sides of ``shape``. A guide has none, nor has a `Side`."""
    match shape:
        case Union() | Intersection() | Difference():
            return shape.operands
        case Translate() | Rotate() | Extrude() | Revolve() | ExtrudeAlong():
            return (shape.operand,)
        case _:
            return ()


def _default_operand(shape: Shape) -> Shape | None:
    """The operand that ``shape`` takes over side names from."""
    if isinstance(shape, (Union, Intersection)):
        return None
    operands = _operands(shape)
    return operands[0] if operands else None


def _walk(shape: Shape) -> Iterator[Shape]:
    yield shape
    for operand in _operands(shape):
        yield from _walk(operand)


# -- geometry -----------------------------------------------------------------


class SideRealizer:
    """Realizes sides as OCC entities of their own.

    It keeps the boundary of each boolean operation until `close`, so the sides of a shape with
    many cuts do not repeat the cutting.
    """

    def __init__(self, gmsh: Any) -> None:
        self._gmsh = gmsh
        self._boundaries: dict[Shape, list[tuple[int, int]]] = {}

    def realize(self, side: Side) -> list[tuple[int, int]]:
        """Realize a side and return its entities; empty if nothing is left of it."""
        return self._realize_in(side.operand, side.source, side.name)

    def close(self) -> None:
        """Remove the boundaries that were kept."""
        for dimtags in self._boundaries.values():
            self._gmsh.model.occ.remove(dimtags, recursive=True)
        self._boundaries.clear()

    def _realize_in(self, shape: Shape, source: Shape | None, name: str) -> list[tuple[int, int]]:
        """Realize the side ``name`` of ``source`` inside ``shape``, or of ``shape`` if ``None``."""
        if source is None or shape == source:
            if name in _own_names(shape):
                return _own_side(self._gmsh, shape, name)
            source = None
            inner = _default_operand(shape)
            operands = () if inner is None else (inner,)
        else:
            operands = tuple(part for part in _operands(shape) if source in _walk(part))
        sides = [
            dimtag
            for part in dict.fromkeys(operands)
            for dimtag in self._realize_in(part, source, name)
        ]
        return self._apply(shape, sides) if sides else []

    def _apply(self, shape: Shape, sides: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Do to sides of its operands what ``shape`` does to the operands."""
        match shape:
            case Translate() | Rotate():
                return shape._move(self._gmsh, sides)
            case Extrude() | Revolve() | ExtrudeAlong():
                try:
                    return shape._sweep(self._gmsh, sides)
                except GeometryError:
                    # An edge on the axis of a revolution sweeps no area.
                    self._gmsh.model.occ.remove(sides, recursive=True)
                    return []
            case Union() | Intersection() | Difference():
                if shape not in self._boundaries:
                    self._boundaries[shape] = _boundary(self._gmsh, shape)
                return _common(self._gmsh, sides, self._boundaries[shape])
            case _:
                raise AssertionError(f"{type(shape).__name__} has no operands")


def _own_side(gmsh: Any, shape: Shape, name: str) -> list[tuple[int, int]]:
    """Realize a side that ``shape`` makes itself."""
    match shape:
        case Rectangle(origin=o, dx=dx, dy=dy):
            corners = [o, o + Vec3(dx, 0), o + Vec3(dx, dy), o + Vec3(0, dy)]
            first = ("y_min", "x_max", "y_max", "x_min").index(name)
            return Line(corners[first], corners[(first + 1) % 4])._realize(gmsh)
        case Box():
            return Polygon(_box_face(shape, name))._realize(gmsh)
        case Polygon(points=points):
            index = _own_names(shape).index(name)
            return Line(points[index], points[(index + 1) % len(points)])._realize(gmsh)
        case Disk(center=center, radius=radius, normal=normal):
            return Circle(center, radius, normal=normal)._realize(gmsh)
        case EllipticalDisk(center=center, rx=rx, ry=ry, normal=normal, x_axis=x_axis):
            return Ellipse(center, rx, ry, normal=normal, x_axis=x_axis)._realize(gmsh)
        case Cylinder(start=start, end=end):
            if name == "side":
                return _faces_of(gmsh, shape, lambda kind, _: kind != "Plane")
            near, far = (start, end) if name == "start" else (end, start)
            return _faces_of(
                gmsh,
                shape,
                lambda kind, middle: (
                    kind == "Plane" and (middle - near).length() < (middle - far).length()
                ),
            )
        case Sphere():
            return _faces_of(gmsh, shape, lambda _kind, _middle: True)
        case Line() | CircleArc() | Polyline() | Path():
            return Point(shape.start if name == "start" else shape.end)._realize(gmsh)
        case Extrude(operand=operand, offset=offset):
            cap = operand if name == "start" else Translate(operand, offset)
            return cap._realize(gmsh)
        case Revolve(operand=operand, angle=angle, pivot=pivot, axis=axis):
            cap = operand if name == "start" else Rotate(operand, angle, pivot=pivot, axis=axis)
            return cap._realize(gmsh)
        case ExtrudeAlong(operand=operand):
            if name == "start":
                return operand._realize(gmsh)
            return _pipe_end(gmsh, shape)
        case _:
            raise AssertionError(f"{type(shape).__name__} makes no sides")


def _box_face(box: Box, name: str) -> list[Vec3]:
    """The corners of a face of a box, in order around it."""
    size = (box.dx, box.dy, box.dz)
    axis = "xyz".index(name[0])
    first, second = (index for index in range(3) if index != axis)
    corners: list[Vec3] = []
    for along_first, along_second in ((0, 0), (1, 0), (1, 1), (0, 1)):
        step = [0.0, 0.0, 0.0]
        step[axis] = size[axis] if name.endswith("max") else 0.0
        step[first] = size[first] * along_first
        step[second] = size[second] * along_second
        corners.append(box.origin + Vec3(*step))
    return corners


def _boundary(gmsh: Any, shape: Shape) -> list[tuple[int, int]]:
    """Realize only the boundary of ``shape``, one dimension down."""
    return _detach_boundary(gmsh, shape._realize(gmsh))


def _detach_boundary(gmsh: Any, dimtags: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return a copy of the outer boundary of realized entities, and remove those."""
    occ = gmsh.model.occ
    occ.synchronize()
    boundary = gmsh.model.getBoundary(dimtags, combined=True, oriented=False, recursive=False)
    copies = occ.copy(boundary) if boundary else []
    occ.remove(dimtags, recursive=True)
    return copies


def _faces_of(gmsh: Any, shape: Shape, keep: Callable[[str, Vec3], bool]) -> list[tuple[int, int]]:
    """Realize the faces of a solid whose surface type and center of mass ``keep`` accepts."""
    occ = gmsh.model.occ
    faces = _boundary(gmsh, shape)
    occ.synchronize()
    kept = [
        face for face in faces if keep(gmsh.model.getType(*face), Vec3(*occ.getCenterOfMass(*face)))
    ]
    occ.remove([face for face in faces if face not in kept], recursive=True)
    return kept


def _common(
    gmsh: Any, sides: list[tuple[int, int]], boundary: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Return the parts of ``sides``, which are consumed, that lie on ``boundary``."""
    occ = gmsh.model.occ
    if not boundary:
        occ.remove(sides, recursive=True)
        return []
    result, _ = occ.intersect(sides, occ.copy(boundary), removeObject=True, removeTool=True)
    dimension = sides[0][0]
    # Where the two only cross or touch, they share something of a lower dimension.
    occ.remove([dimtag for dimtag in result if dimtag[0] != dimension], recursive=True)
    return [dimtag for dimtag in result if dimtag[0] == dimension]


def _pipe_end(gmsh: Any, shape: ExtrudeAlong) -> list[tuple[int, int]]:
    """Realize the end of a swept shape: its boundary without the start and the swept sides."""
    occ = gmsh.model.occ
    others = shape.operand._realize(gmsh)
    edges = _boundary(gmsh, shape.operand)
    if edges:
        others += shape._sweep(gmsh, edges)
    result, _ = occ.cut(_boundary(gmsh, shape), others, removeObject=True, removeTool=True)
    dimension = shape.operand.dimension
    return [dimtag for dimtag in result if dimtag[0] == dimension]
