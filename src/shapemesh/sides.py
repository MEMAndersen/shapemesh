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
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .constants import CONNECTIVITY_TOLERANCE
from .errors import GeometryError
from .shapes import (
    _GLOBAL_AXES,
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
    _finite_float,
    _plane_axes,
    _rotate_about_axis,
)

__all__ = ["Side", "SideDirection", "SidePart", "side_names", "sides_of"]

type SidePart = Sequence[float | None] | Sequence[Sequence[float | None]]
"""A pair ``(from, to)``, or one for each direction of a side."""


@dataclass(frozen=True, slots=True)
class SideDirection:
    """A direction to measure in along a `Side`.

    Args:
        length: How far the side reaches: a length, or an angle in radians.
        is_angle: Whether the direction goes round, so that distances are angles.
    """

    length: float
    is_angle: bool = False


_AROUND = SideDirection(2.0 * math.pi, is_angle=True)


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
            equal shapes, the side is the one of the shape that is nested least deeply, or of all
            of those at that depth.
        part: The part of the side to use, or ``None`` for all of it. It is a pair ``(from, to)``
            for each direction of the side, measured from where the side starts before any cuts,
            or a single pair if there is one direction. ``to`` can be ``None`` for the end. See
            ``docs/sides.md`` for the directions of each side.
        label: An optional physical-group name.

    Raises:
        GeometryError: If ``operand`` or ``source`` is not a shape, ``source`` is not part of
            ``operand``, there is no side with that name, or ``part`` does not fit on the side.
            If a boolean operation left nothing of the side, `build` raises it.
        LabelError: If ``label`` is invalid.

    Examples:
        >>> hole = Disk((2, 1), 0.3)
        >>> wall = Rectangle((0, 0), 4, 2) - hole
        >>> top = Side(wall, "y_max", label="top")
        >>> rim = Side(wall, "edge", source=hole, label="rim")
        >>> bearing = Side(wall, "y_min", part=(0.2, 0.6), label="bearing")
    """

    operand: Shape
    name: str
    source: Shape | None
    part: tuple[tuple[float, float | None], ...] | None

    def __init__(
        self,
        operand: Shape,
        name: str,
        *,
        source: Shape | None = None,
        part: SidePart | None = None,
        label: str | None = None,
    ) -> None:
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "operand", operand)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "part", part)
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
        if self.part is not None:
            object.__setattr__(self, "part", self._normalize_part(self.part))
        Shape.__post_init__(self)

    def _normalize_part(self, part: object) -> tuple[tuple[float, float | None], ...]:
        layouts = list(_layouts(self.operand, self.source, self.name))
        sizes = {layout.directions for layout in layouts if layout is not None}
        if None in layouts:
            raise GeometryError(f"the side {self.name!r} cannot be divided with part")
        if len(sizes) > 1:
            raise GeometryError(f"part is unclear, because the sides {self.name!r} differ in size")
        (size,) = sizes
        if not size:
            raise GeometryError(f"the side {self.name!r} is a point, so it has no parts")
        if not isinstance(part, Sequence) or isinstance(part, (str, bytes)):
            raise GeometryError("part must be a pair (from, to), or one for each direction")
        given = cast("Sequence[object]", part)
        if len(size) == len(given) - 1 == 1 and (
            isinstance(given[0], str) or not isinstance(given[0], Sequence)
        ):
            given = (given,)
        if len(given) != len(size):
            raise GeometryError(
                f"part needs {len(size)} pair(s) (from, to) for the side {self.name!r}, "
                f"got {len(given)}"
            )
        return tuple(
            _normalize_range(pair, direction, self.name)
            for pair, direction in zip(given, size, strict=True)
        )

    @property
    def directions(self) -> tuple[SideDirection, ...]:
        """The directions that ``part`` is measured in, for the whole side before cuts.

        Empty if the side is a point or cannot be divided.
        """
        layout = self._layout()
        return () if layout is None else layout.directions

    def point_at(self, *distances: float) -> Vec3:
        """Return the point at a distance along each of the `directions`.

        The distances are measured as in ``part``, from where the whole side starts, also if this
        is a part of it. They can go past the end, and cuts are left out of account. If equal
        shapes give several sides, the point is on the first one.

        Args:
            distances: A length, or an angle in radians, for each direction.

        Returns:
            The point.

        Raises:
            GeometryError: If the side cannot be divided, or the number of distances differs from
                the number of directions.

        Examples:
            >>> Side(Rectangle((1, 0), 4, 2), "y_max").point_at(0.5)
            Vec3(x=1.5, y=2.0, z=0.0)
        """
        layout = self._layout()
        if layout is None:
            raise GeometryError(f"the side {self.name!r} has no directions to measure in")
        if len(distances) != len(layout.directions):
            raise GeometryError(
                f"the side {self.name!r} has {len(layout.directions)} direction(s), "
                f"got {len(distances)} distance(s)"
            )
        return layout.at([_finite_float(distance, "a distance") for distance in distances])

    def _layout(self) -> _Layout | None:
        return next(_layouts(self.operand, self.source, self.name))

    @property
    def dimension(self) -> int:
        """The topological dimension of the side, one below that of the operand."""
        return self.operand.dimension - 1

    def _realize(self, gmsh: Any) -> list[tuple[int, int]]:
        return self._check_left(realize_sides(gmsh, self.operand, [self])[self])

    def _check_left(self, dimtags: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Return the entities of the side, or raise if there are none."""
        if not dimtags:
            origin = self.operand if self.source is None else self.source
            label = "" if self.label is None else f" (label {self.label!r})"
            raise GeometryError(
                f"nothing is left of the side {self.name!r} of the {type(origin).__name__}{label}"
            )
        return dimtags


def _normalize_range(
    pair: object, direction: SideDirection, name: str
) -> tuple[float, float | None]:
    if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)):
        raise GeometryError(f"part must hold pairs (from, to), got {pair!r}")
    ends = cast("Sequence[object]", pair)
    if len(ends) != 2:
        raise GeometryError(f"part must hold pairs (from, to), got {pair!r}")
    start = _finite_float(ends[0], "the start of a part")
    end = None if ends[1] is None else _finite_float(ends[1], "the end of a part")
    last = direction.length if end is None else end
    slack = CONNECTIVITY_TOLERANCE * direction.length
    if last <= start:
        raise GeometryError(f"a part of the side {name!r} must end after {start:g}, got {last:g}")
    if direction.is_angle and _full_turn(direction.length):
        fits = last - start <= direction.length + slack
    else:
        fits = start >= -slack and last <= direction.length + slack
    if not fits:
        raise GeometryError(
            f"the part from {start:g} to {last:g} is not on the side {name!r}, "
            f"which is {direction.length:g} long"
        )
    return start, end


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


def _outermost(shape: Shape, source: Shape) -> tuple[Shape, ...]:
    """The operands of ``shape`` that hold ``source`` least deeply, each once."""
    depths = {operand: _depth(operand, source) for operand in _operands(shape)}
    least = min((depth for depth in depths.values() if depth is not None), default=None)
    return tuple(operand for operand, depth in depths.items() if depth == least is not None)


def _depth(shape: Shape, source: Shape) -> int | None:
    """How deeply ``source`` is nested in ``shape``, or ``None`` if it is not in there."""
    if shape == source:
        return 0
    depths = [_depth(operand, source) for operand in _operands(shape)]
    return min((depth + 1 for depth in depths if depth is not None), default=None)


def _walk(shape: Shape) -> Iterator[Shape]:
    yield shape
    for operand in _operands(shape):
        yield from _walk(operand)


# -- layout -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Layout:
    """The directions of a side before cuts, and the point at a distance along each of them."""

    directions: tuple[SideDirection, ...]
    at: Callable[[Sequence[float]], Vec3]


def _layouts(shape: Shape, source: Shape | None, name: str) -> Iterator[_Layout | None]:
    """The layout of a side for each place it is at; ``None`` if it has no directions."""
    if source is None or shape == source:
        if name in _own_names(shape):
            yield _own_layout(shape, name)
            return
        source = None
        inner = _default_operand(shape)
        operands = () if inner is None else (inner,)
    else:
        operands = _outermost(shape, source)
    for operand in operands:
        for layout in _layouts(operand, source, name):
            yield None if layout is None else _carried(layout, shape)


def _carried(layout: _Layout, shape: Shape) -> _Layout | None:
    """The layout that a side of an operand of ``shape`` has in ``shape``."""
    at = layout.at
    match shape:
        case Translate() | Rotate():
            return _Layout(layout.directions, lambda steps: _moved(at(steps), shape))
        case Extrude(offset=offset):
            way = offset.normalized()
            return _Layout(
                (*layout.directions, SideDirection(offset.length())),
                lambda steps: at(steps[:-1]) + _scaled(way, steps[-1]),
            )
        case Revolve(operand=operand, angle=angle, pivot=pivot, axis=axis):
            sign = math.copysign(1.0, angle)
            return _Layout(
                (*layout.directions, SideDirection(abs(angle), is_angle=True)),
                lambda steps: _moved(
                    at(steps[:-1]), Rotate(operand, sign * steps[-1], pivot=pivot, axis=axis)
                ),
            )
        case ExtrudeAlong():
            return None
        case _:
            return layout


def _own_layout(shape: Shape, name: str) -> _Layout | None:
    """The layout of a side that ``shape`` makes itself."""
    match shape:
        case Rectangle(origin=origin, dx=dx, dy=dy):
            corner = origin + Vec3(dx if name == "x_max" else 0, dy if name == "y_max" else 0)
            way, length = (Vec3(0, 1), dy) if name[0] == "x" else (Vec3(1, 0), dx)
            return _flat(corner, (way, length))
        case Box(origin=origin, dx=dx, dy=dy, dz=dz):
            axes = list(zip("xyz", _GLOBAL_AXES, (dx, dy, dz), strict=True))
            corner = origin
            if name.endswith("max"):
                corner += next(_scaled(way, size) for axis, way, size in axes if axis == name[0])
            return _flat(corner, *((way, size) for axis, way, size in axes if axis != name[0]))
        case Polygon():
            start, end = _polygon_edge(shape, name)
            return _flat(start, ((end - start).normalized(), (end - start).length()))
        case Disk(center=center, radius=radius, normal=normal):
            return _Layout((_AROUND,), lambda steps: _on_circle(center, radius, normal, steps[0]))
        case Cylinder(start=start, end=end, radius=radius) if name == "side":
            axis = (end - start).normalized()
            return _Layout(
                (_AROUND, SideDirection((end - start).length())),
                lambda steps: _on_circle(start, radius, axis, steps[0]) + _scaled(axis, steps[1]),
            )
        case Extrude(operand=Rectangle() as area) | Revolve(operand=Rectangle() as area):
            cap = _flat(area.origin, (Vec3(1, 0), area.dx), (Vec3(0, 1), area.dy))
            return cap if name == "start" else _carried(cap, _to_end(shape, area))
        case Line() | CircleArc() | Polyline() | Path():
            point = shape.start if name == "start" else shape.end
            return _Layout((), lambda _: point)
        case _:
            return None


def _flat(corner: Vec3, *ways: tuple[Vec3, float]) -> _Layout:
    """The layout of a straight edge or a flat face, from unit directions and lengths."""

    def at(steps: Sequence[float]) -> Vec3:
        point = corner
        for step, (way, _) in zip(steps, ways, strict=True):
            point += _scaled(way, step)
        return point

    return _Layout(tuple(SideDirection(length) for _, length in ways), at)


def _to_end(shape: Extrude | Revolve, area: Shape) -> Translate | Rotate:
    """The move of ``area`` from the start of a sweep to its end."""
    if isinstance(shape, Extrude):
        return Translate(area, shape.offset)
    return Rotate(area, shape.angle, pivot=shape.pivot, axis=shape.axis)


def _moved(point: Vec3, move: Translate | Rotate) -> Vec3:
    if isinstance(move, Translate):
        return point + move.offset
    return move.pivot + _rotate_about_axis(point - move.pivot, move.angle, move.axis)


def _on_circle(center: Vec3, radius: float, normal: Vec3, angle: float) -> Vec3:
    """The point at an angle from the local x-axis of a circle."""
    _, x_axis, y_axis = _plane_axes(normal, None)
    return (
        center
        + _scaled(x_axis, radius * math.cos(angle))
        + _scaled(y_axis, radius * math.sin(angle))
    )


def _scaled(vector: Vec3, factor: float) -> Vec3:
    return Vec3(vector.x * factor, vector.y * factor, vector.z * factor)


def _polygon_edge(polygon: Polygon, name: str) -> tuple[Vec3, Vec3]:
    index = _own_names(polygon).index(name)
    return polygon.points[index], polygon.points[(index + 1) % len(polygon.points)]


# -- geometry -----------------------------------------------------------------


def realize_sides(
    gmsh: Any,
    shape: Shape,
    sides: Iterable[Side],
    realized: list[tuple[int, int]] | None = None,
) -> dict[Side, list[tuple[int, int]]]:
    """Realize sides of ``shape`` as OCC entities of their own.

    Args:
        gmsh: The Gmsh module.
        shape: The operand of all the sides.
        sides: The sides to realize.
        realized: The entities of ``shape`` if it is realized already. Its boundary is then taken
            from them, and they are left as they are.

    Returns:
        The entities of each side; none if nothing is left of it. Sides that coincide can share
        entities.
    """
    asked = {side: (side.source, side.name, side.part) for side in sides}
    found = _realize_in(gmsh, shape, dict.fromkeys(asked.values()), realized)
    return {side: found[ask] for side, ask in asked.items()}


type _Part = tuple[tuple[float, float | None], ...]

# What is asked of a shape: the side with this name of a source inside it, or of itself if None,
# and the part of it.
type _Ask = tuple[Shape | None, str, _Part | None]


def _realize_in(
    gmsh: Any, shape: Shape, asked: Iterable[_Ask], realized: list[tuple[int, int]] | None = None
) -> dict[_Ask, list[tuple[int, int]]]:
    """Realize all the asked sides together, because a boolean operation is slow."""
    found: dict[_Ask, list[tuple[int, int]]] = {ask: [] for ask in asked}
    own = _own_names(shape)
    inner = _default_operand(shape)
    below: dict[Shape, dict[_Ask, list[_Ask]]] = {}
    sweeps = isinstance(shape, (Extrude, Revolve, ExtrudeAlong))
    for ask in found:
        source, name, part = ask
        # The last direction of a swept side is that of the sweep.
        inner_part = part[:-1] or None if part and sweeps else part
        if source is None or source == shape:
            if name in own:
                found[ask] = _own_side(gmsh, shape, name, part)
            elif inner is not None:
                below.setdefault(inner, {}).setdefault((None, name, inner_part), []).append(ask)
        else:
            for operand in _outermost(shape, source):
                asks = below.setdefault(operand, {})
                asks.setdefault((source, name, inner_part), []).append(ask)
    passed: dict[_Ask, list[tuple[int, int]]] = {}
    for operand, asks in below.items():
        for ask, dimtags in _realize_in(gmsh, operand, asks).items():
            for origin in asks[ask]:
                passed.setdefault(origin, []).extend(dimtags)
    before = list(dict.fromkeys(dimtag for dimtags in passed.values() for dimtag in dimtags))
    if not before:
        return found
    if isinstance(shape, (Extrude, Revolve, ExtrudeAlong)):
        return found | _sweep_sides(gmsh, shape, passed)
    after = _apply(gmsh, shape, before, realized)
    for ask, dimtags in passed.items():
        found[ask] = list(dict.fromkeys(new for old in dimtags for new in after[old]))
    return found


def _apply(
    gmsh: Any,
    shape: Shape,
    sides: list[tuple[int, int]],
    realized: list[tuple[int, int]] | None,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Do to sides of its operands what a transform or boolean does to the operands."""
    match shape:
        case Translate() | Rotate():
            shape._move(gmsh, sides)
            return {side: [side] for side in sides}
        case Union() | Intersection() | Difference():
            boundary = (
                _boundary(gmsh, shape) if realized is None else _copy_boundary(gmsh, realized)
            )
            return _common(gmsh, sides, boundary)
        case _:
            raise AssertionError(f"{type(shape).__name__} does not keep the dimension")


def _sweep_sides(
    gmsh: Any,
    shape: Extrude | Revolve | ExtrudeAlong,
    passed: dict[_Ask, list[tuple[int, int]]],
) -> dict[_Ask, list[tuple[int, int]]]:
    """Sweep sides of the operand, each over its part of the way."""
    occ = gmsh.model.occ
    swept: dict[tuple[tuple[int, int], tuple[float, float | None] | None], list[tuple[int, int]]]
    swept = {}
    found: dict[_Ask, list[tuple[int, int]]] = {}
    for ask, dimtags in passed.items():
        part = ask[2]
        reach = part[-1] if part else None
        for side in dimtags:
            if (side, reach) not in swept:
                swept[side, reach] = _sweep_side(gmsh, shape, occ.copy([side]), reach)
        found[ask] = list(dict.fromkeys(new for side in dimtags for new in swept[side, reach]))
    occ.remove(list(dict.fromkeys(side for side, _ in swept)), recursive=True)
    return found


def _sweep_side(
    gmsh: Any,
    shape: Extrude | Revolve | ExtrudeAlong,
    side: list[tuple[int, int]],
    reach: tuple[float, float | None] | None,
) -> list[tuple[int, int]]:
    sweep = shape
    if reach is not None:
        before, sweep = _part_of_sweep(shape, reach)
        if before is not None:
            before._move(gmsh, side)
    try:
        return sweep._sweep(gmsh, side)
    except GeometryError:
        # An edge on the axis of a revolution sweeps no area.
        gmsh.model.occ.remove(side, recursive=True)
        return []


def _part_of_sweep(
    shape: Extrude | Revolve | ExtrudeAlong, reach: tuple[float, float | None]
) -> tuple[Translate | Rotate | None, Extrude | Revolve]:
    """The move to where a part of a sweep starts, and the sweep from there."""
    start, end = reach
    operand = shape.operand
    if isinstance(shape, Extrude):
        way = shape.offset.normalized()
        length = shape.offset.length() if end is None else end
        before = Translate(operand, _scaled(way, start)) if start else None
        return before, Extrude(operand, _scaled(way, length - start))
    assert isinstance(shape, Revolve)
    sign = math.copysign(1.0, shape.angle)
    angle = abs(shape.angle) if end is None else end
    turned = Rotate(operand, sign * start, pivot=shape.pivot, axis=shape.axis) if start else None
    return turned, Revolve(operand, sign * (angle - start), pivot=shape.pivot, axis=shape.axis)


def _common(
    gmsh: Any, sides: list[tuple[int, int]], boundary: list[tuple[int, int]]
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Return the parts of each side that lie on ``boundary``, consuming both."""
    occ = gmsh.model.occ
    if not boundary:
        occ.remove(sides, recursive=True)
        return {side: [] for side in sides}
    # Gmsh reports a side that is gone by its old tag, and gives new parts the first free tags
    # after the highest one. An entity with a higher tag keeps the old tags from being used again.
    guard = occ.copy(boundary[:1])
    result, pieces = occ.intersect(sides, boundary, removeObject=True, removeTool=True)
    occ.remove(guard, recursive=True)
    dimension = sides[0][0]
    # Where the two only cross or touch, they share something of a lower dimension.
    occ.remove([dimtag for dimtag in result if dimtag[0] != dimension], recursive=True)
    return {
        side: [piece for piece in parts if piece[0] == dimension]
        for side, parts in zip(sides, pieces[: len(sides)], strict=True)
    }


def _own_side(
    gmsh: Any, shape: Shape, name: str, part: _Part | None = None
) -> list[tuple[int, int]]:
    """Realize a side that ``shape`` makes itself, or a part of it."""
    if part is not None:
        return _own_part(shape, name, part)._realize(gmsh)
    match shape:
        case Rectangle(origin=o, dx=dx, dy=dy):
            corners = [o, o + Vec3(dx, 0), o + Vec3(dx, dy), o + Vec3(0, dy)]
            first = ("y_min", "x_max", "y_max", "x_min").index(name)
            return Line(corners[first], corners[(first + 1) % 4])._realize(gmsh)
        case Box():
            return Polygon(_box_face(shape, name))._realize(gmsh)
        case Polygon():
            return Line(*_polygon_edge(shape, name))._realize(gmsh)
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


def _own_part(shape: Shape, name: str, part: _Part) -> Shape:
    """The part of a side that ``shape`` makes itself, as a shape."""
    layout = _own_layout(shape, name)
    assert layout is not None
    at = layout.at
    ranges = [
        (start, direction.length if end is None else end)
        for (start, end), direction in zip(part, layout.directions, strict=True)
    ]
    first, last = ranges[0]
    angle = min(last - first, 2.0 * math.pi)
    match shape:
        case Rectangle() | Polygon():
            return Line(at([first]), at([last]))
        case Box():
            low, high = ranges[1]
            return Polygon([at([first, low]), at([last, low]), at([last, high]), at([first, high])])
        case Disk(center=center, radius=radius, normal=normal):
            if math.isclose(angle, 2.0 * math.pi):
                return Circle(center, radius, normal=normal)
            return CircleArc(center, at([first]), angle, normal=normal)
        case Cylinder(start=start, end=end):
            line = Line(at([first, ranges[1][0]]), at([first, ranges[1][1]]))
            return Revolve(line, angle, pivot=start, axis=end - start)
        case Extrude(operand=Rectangle() as area) | Revolve(operand=Rectangle() as area):
            low, high = ranges[1]
            cap = Rectangle(area.origin + Vec3(first, low), last - first, high - low)
            return cap if name == "start" else _to_end(shape, cap)
        case _:
            raise AssertionError(f"{type(shape).__name__} has no parts of {name!r}")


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
    copies = _copy_boundary(gmsh, dimtags)
    gmsh.model.occ.remove(dimtags, recursive=True)
    return copies


def _copy_boundary(gmsh: Any, dimtags: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return a copy of the outer boundary of realized entities."""
    gmsh.model.occ.synchronize()
    boundary = gmsh.model.getBoundary(dimtags, combined=True, oriented=False, recursive=False)
    return gmsh.model.occ.copy(boundary) if boundary else []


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
