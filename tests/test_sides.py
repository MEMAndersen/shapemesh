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

import dataclasses
import itertools
import math
import random

import gmsh
import numpy as np
import pytest

from shapemesh import (
    Box,
    BuildError,
    Circle,
    CircleArc,
    Cylinder,
    Difference,
    Disk,
    ElementType,
    EllipticalDisk,
    Extrude,
    ExtrudeAlong,
    GeometryError,
    Intersection,
    Line,
    MeshSettings,
    Path,
    Point,
    Polygon,
    Polyline,
    Rectangle,
    Revolve,
    Rotate,
    ShapeFormatError,
    Side,
    SideDirection,
    Sphere,
    Translate,
    Union,
    Vec3,
    build,
    build_sides,
    load_shapes,
    save_shapes,
    shapes_from_dict,
    shapes_to_dict,
    side_names,
    sides_of,
)
from shapemesh.sides import realize_sides

SETTINGS = MeshSettings(element_size=0.25)
FINE = MeshSettings(element_size=0.05)
RTOL = 1e-9
CURVED_RTOL = 0.01

WALL = Rectangle((0, 0), 4, 2)
BLOCK = Box((0, 0, 0), 1, 2, 3)
PROFILE = Rectangle((1, 0), 1, 2)


def _coords(mesh, node_tags):
    order = np.argsort(mesh.nodes.tags)
    return mesh.nodes.coords[order[np.searchsorted(mesh.nodes.tags, node_tags, sorter=order)]]


def _measure(mesh, entities):
    """Number of points, length or area of the elements on the entities."""
    total = 0.0
    for block in mesh.element_blocks:
        if (block.entity_dim, block.entity_tag) not in entities:
            continue
        points = _coords(mesh, block.connectivity)
        if block.type is ElementType.POINT1:
            total += len(points)
        elif block.type is ElementType.LINE2:
            total += np.linalg.norm(points[:, 1] - points[:, 0], axis=1).sum()
        else:
            assert block.type is ElementType.TRI3
            cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            total += np.linalg.norm(cross, axis=1).sum() / 2
    return total


def _box_of(mesh, entities):
    """Lower and upper corner of the nodes on the entities."""
    tags = np.concatenate(
        [
            b.connectivity.ravel()
            for b in mesh.element_blocks
            if (b.entity_dim, b.entity_tag) in entities
        ]
    )
    points = _coords(mesh, tags)
    return points.min(axis=0), points.max(axis=0)


def _built(side, settings=SETTINGS):
    """Mesh the operand with the labelled side; return the mesh and the entities of the side."""
    side = dataclasses.replace(side, label="side")
    mesh = build([side.operand, side], settings)
    return mesh, mesh.physical_group("side", side.dimension).entities


@pytest.mark.parametrize(
    ("shape", "name", "low", "high"),
    [
        (WALL, "x_min", (0, 0, 0), (0, 2, 0)),
        (WALL, "x_max", (4, 0, 0), (4, 2, 0)),
        (WALL, "y_min", (0, 0, 0), (4, 0, 0)),
        (WALL, "y_max", (0, 2, 0), (4, 2, 0)),
        (BLOCK, "x_min", (0, 0, 0), (0, 2, 3)),
        (BLOCK, "x_max", (1, 0, 0), (1, 2, 3)),
        (BLOCK, "y_min", (0, 0, 0), (1, 0, 3)),
        (BLOCK, "y_max", (0, 2, 0), (1, 2, 3)),
        (BLOCK, "z_min", (0, 0, 0), (1, 2, 0)),
        (BLOCK, "z_max", (0, 0, 3), (1, 2, 3)),
        (Polygon([(0, 0), (2, 0), (0, 1)]), "edge_0", (0, 0, 0), (2, 0, 0)),
        (Polygon([(0, 0), (2, 0), (0, 1)]), "edge_2", (0, 0, 0), (0, 1, 0)),
        (Cylinder((0, 0, 0), (0, 0, 2), 0.5), "start", (-0.5, -0.5, 0), (0.5, 0.5, 0)),
        (Cylinder((0, 0, 0), (0, 0, 2), 0.5), "end", (-0.5, -0.5, 2), (0.5, 0.5, 2)),
        (Cylinder((0, 0, 0), (0, 0, 2), 0.5), "side", (-0.5, -0.5, 0), (0.5, 0.5, 2)),
        (Line((0, 0), (3, 1)), "end", (3, 1, 0), (3, 1, 0)),
        (CircleArc((0, 0), (1, 0), math.pi / 2), "end", (0, 1, 0), (0, 1, 0)),
        (Polyline([(0, 0), (1, 0), (1, 5)]), "start", (0, 0, 0), (0, 0, 0)),
        (Extrude(WALL, (0, 0, 1)), "start", (0, 0, 0), (4, 2, 0)),
        (Extrude(WALL, (0, 0, 1)), "end", (0, 0, 1), (4, 2, 1)),
        (Extrude(WALL, (0, 0, 1)), "y_max", (0, 2, 0), (4, 2, 1)),
        (Revolve(PROFILE, math.pi / 2, axis=(0, 1, 0)), "end", (0, 0, -2), (0, 2, -1)),
        (Revolve(PROFILE, math.pi / 2, axis=(0, 1, 0)), "y_max", (0, 2, -2), (2, 2, 0)),
        (Translate(WALL, (0, 5)), "y_max", (0, 7, 0), (4, 7, 0)),
        (Rotate(WALL, math.pi), "y_max", (-4, -2, 0), (0, -2, 0)),
    ],
)
def test_side_lies_where_its_name_says(shape, name, low, high):
    mesh, entities = _built(Side(shape, name), FINE if shape.dimension == 1 else SETTINGS)
    found_low, found_high = _box_of(mesh, entities)
    # A mesh of a circle need not have nodes at its outermost points.
    np.testing.assert_allclose(found_low, low, atol=0.02)
    np.testing.assert_allclose(found_high, high, atol=0.02)


ALL_KINDS = [
    WALL,
    BLOCK,
    Polygon([(0, 0), (2, 0), (0, 1)]),
    Disk((0, 0), 1),
    EllipticalDisk((0, 0), 1, 0.5),
    Sphere((0, 0, 0), 1),
    Cylinder((0, 0, 0), (1, 1, 1), 0.5),
    Extrude(Disk((0, 0), 1), (0, 0, 1)),
    Revolve(PROFILE, 2 * math.pi, axis=(0, 1, 0)),
    Revolve(PROFILE, -math.pi / 2, axis=(0, 1, 0)),
    ExtrudeAlong(Rectangle((-0.2, -0.2), 0.4, 0.4), Line((0, 0, 0), (0, 0, 2))),
    ExtrudeAlong(
        Disk((0, 0), 0.2),
        Path(
            Line((0, 0, 0), (0, 0, 1)),
            CircleArc((1, 0, 1), (0, 0, 1), math.pi / 2, normal=(0, 1, 0)),
        ),
    ),
    Rotate(Translate(BLOCK, (1, 2, 3)), 0.3, axis=(1, 1, 0)),
    Difference(WALL, Disk((2, 1), 0.3)),
    Difference(BLOCK, Cylinder((0.5, 1, -1), (0.5, 1, 4), 0.2)),
    Union(WALL, Rectangle((1, 2), 1, 3)),
    Intersection(WALL, Disk((0, 0), 1.5)),
    Extrude(Difference(WALL, Disk((2, 1), 0.3)), (0, 0, 1)),
]


@pytest.mark.parametrize("shape", ALL_KINDS, ids=lambda shape: type(shape).__name__)
def test_the_sides_are_the_whole_boundary_and_add_nothing_to_the_mesh(shape):
    plain = build(shape, SETTINGS)
    boundary: dict[int, int] = {}
    for entity in plain.entities(dim=shape.dimension):
        for _, tag in entity.boundary:
            boundary[abs(tag)] = boundary.get(abs(tag), 0) + 1

    named = build_sides(shape, SETTINGS)
    for dim in range(4):
        assert len(named.mesh.entities(dim=dim)) == len(plain.entities(dim=dim))
    covered = [dimtag for dimtags in named.sides.values() for dimtag in dimtags]
    assert len(covered) == len(set(covered)) == len(boundary)
    if not isinstance(shape, (Union, Intersection, Difference)):
        assert all(named.sides.values())


def test_hole_is_named_by_the_shape_that_cut_it():
    hole = Disk((2, 1), 0.3)
    mesh, entities = _built(Side(WALL - hole, "edge", source=hole), FINE)
    np.testing.assert_allclose(_measure(mesh, entities), 2 * math.pi * 0.3, rtol=CURVED_RTOL)


def test_side_split_by_a_cut_keeps_both_parts():
    notch = Rectangle((1, 1), 1, 3)
    mesh, entities = _built(Side(WALL - notch, "y_max"))
    assert len(entities) == 2
    np.testing.assert_allclose(_measure(mesh, entities), 3.0, rtol=RTOL)
    mesh, entities = _built(Side(WALL - notch, "y_min", source=notch))
    np.testing.assert_allclose(_measure(mesh, entities), 1.0, rtol=RTOL)


def test_sides_joined_into_one_edge_stay_apart():
    left, right = Rectangle((0, 0), 1, 1), Rectangle((1, 0), 2, 1)
    joined = left | right
    assert len(build(joined, SETTINGS).entities(dim=1)) == 4
    mesh, entities = _built(Side(joined, "y_max", source=right))
    np.testing.assert_allclose(_measure(mesh, entities), 2.0, rtol=RTOL)
    assert len(mesh.entities(dim=2)) == 1


def test_side_that_is_gone_gets_no_part_of_another_in_any_order():
    left, right = Rectangle((0, 0), 2, 1), Rectangle((1, 0), 2, 1)
    joined = left | right
    gone = {Side(joined, "x_max", source=left), Side(joined, "x_min", source=right)}
    sides = list(sides_of(joined))
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for seed in range(60):
            random.Random(seed).shuffle(sides)
            gmsh.model.add("sides")
            found = realize_sides(gmsh, joined, sides)
            assert {side for side, dimtags in found.items() if not dimtags} == gone
            gmsh.model.remove()
    finally:
        gmsh.finalize()


def test_side_removed_by_a_cut_is_an_error_that_names_it():
    cut = WALL - Rectangle((-1, 1), 6, 3)
    side = Side(cut, "y_max", label="load")
    with pytest.raises(GeometryError, match=r"nothing is left of the side 'y_max'.*'load'"):
        build([cut, side], SETTINGS)
    assert build_sides(cut, SETTINGS).sides[Side(cut, "y_max")] == ()


def test_side_shared_with_another_shape_is_split_where_that_one_ends():
    column = Rectangle((1, 2), 1, 3, label="column")
    top = Side(WALL, "y_max", label="top")
    foot = Side(column, "y_min", label="foot")
    mesh = build([WALL, column, top, foot], SETTINGS)
    entities = mesh.physical_group("top", 1).entities
    assert len(entities) == 3
    assert set(mesh.physical_group("foot", 1).entities) < set(entities)
    np.testing.assert_allclose(_measure(mesh, entities), 4.0, rtol=RTOL)


def test_part_of_a_side_is_its_intersection_with_a_line():
    part = Intersection(Side(WALL, "y_max"), Line((1, 2), (2.5, 2)), label="part")
    mesh = build([WALL, part], SETTINGS)
    entities = mesh.physical_group("part", 1).entities
    np.testing.assert_allclose(_measure(mesh, entities), 1.5, rtol=RTOL)
    assert len(mesh.entities(dim=2)) == 1


def test_part_of_a_face_is_its_intersection_with_an_area():
    part = Intersection(Side(BLOCK, "z_max"), Disk((0.5, 1, 3), 0.3), label="part")
    mesh = build([BLOCK, part], MeshSettings(element_size=0.1))
    entities = mesh.physical_group("part", 2).entities
    np.testing.assert_allclose(_measure(mesh, entities), math.pi * 0.09, rtol=0.03)
    assert len(mesh.entities(dim=3)) == 1


def test_sides_at_finds_both_shapes_that_share_an_edge():
    column = Rectangle((1, 2), 1, 3)
    named = build_sides([WALL, column], SETTINGS)
    (shared,) = named.sides[Side(column, "y_min")]
    assert set(named.sides_at(*shared)) == {Side(column, "y_min"), Side(WALL, "y_max")}
    assert named.sides_at(1, 9999) == ()


def test_extrusion_can_hide_a_name_of_its_operand():
    line = Line((0, 0), (1, 0))
    area = Extrude(line, (0, 2))
    assert side_names(area) == ("start", "end")
    mesh, entities = _built(Side(area, "end"))
    np.testing.assert_allclose(_box_of(mesh, entities), [(0, 2, 0), (1, 2, 0)], atol=RTOL)
    mesh, entities = _built(Side(area, "end", source=line))
    np.testing.assert_allclose(_box_of(mesh, entities), [(1, 0, 0), (1, 2, 0)], atol=RTOL)
    assert len(sides_of(area)) == 4


def test_equal_shapes_moved_apart_have_sides_of_their_own():
    hole = Disk((0, 0), 0.2)
    left, right = Translate(hole, (1, 1)), Translate(hole, (3, 1))
    wall = Difference(WALL, left, right)
    named = build_sides(wall, SETTINGS)
    assert len(named.sides[Side(wall, "edge", source=left)]) == 1
    assert len(named.sides[Side(wall, "edge", source=right)]) == 1
    _, both = _built(Side(wall, "edge", source=hole))
    assert len(both) == 2


def test_edge_on_the_axis_of_a_revolution_has_no_side():
    solid = Revolve(Rectangle((0, 0), 1, 2), 2 * math.pi, axis=(0, 1, 0))
    sides = build_sides(solid, SETTINGS).sides
    assert sides[Side(solid, "x_min")] == ()
    assert len(sides[Side(solid, "x_max")]) == 1


def test_polygon_side_names_survive_a_new_point():
    before = Polygon([(0, 0), (2, 0), (0, 1)], side_names=["foot", None, "back"])
    after = Polygon([(0, 0), (1, -1), (2, 0), (0, 1)], side_names=[None, "foot", None, "back"])
    assert side_names(before) == ("foot", "edge_1", "back")
    for polygon in (before, after):
        mesh, entities = _built(Side(polygon, "back"))
        np.testing.assert_allclose(_box_of(mesh, entities), [(0, 0, 0), (0, 1, 0)], atol=RTOL)


@pytest.mark.parametrize(
    "names", [["a"], "abc", ["a", "a", "b"], ["edge_1", None, "b"], ["", "a", "b"], [1, "a", "b"]]
)
def test_invalid_polygon_side_names(names):
    with pytest.raises(GeometryError, match="side"):
        Polygon([(0, 0), (2, 0), (0, 1)], side_names=names)


def test_unknown_names_and_sources_are_errors_that_say_what_exists():
    with pytest.raises(GeometryError, match=r"no side 'top'; its sides are x_min, x_max, y_min"):
        Side(WALL, "top")
    with pytest.raises(GeometryError, match="pass source"):
        Side(WALL | Rectangle((4, 0), 1, 1), "x_min")
    with pytest.raises(GeometryError, match="not part of"):
        Side(WALL, "edge", source=Disk((0, 0), 1))
    with pytest.raises(GeometryError, match="no named sides"):
        Side(Circle((0, 0), 1), "start")
    with pytest.raises(GeometryError, match="Shape instance"):
        Side("wall", "x_min")  # type: ignore[arg-type]
    assert side_names(Point((0, 0))) == ()


def test_sides_survive_saving(tmp_path):
    hole = Disk((2, 1), 0.3)
    wall = Difference(WALL, hole, label="wall")
    polygon = Polygon([(0, 0), (2, 0), (0, 1)], side_names=["foot", None, None])
    shapes = [
        wall,
        Side(wall, "y_max", label="top"),
        Side(wall, "edge", source=hole, label="rim"),
        polygon,
        Side(polygon, "foot"),
    ]
    save_shapes(tmp_path / "shapes.json", shapes)
    loaded, _ = load_shapes(tmp_path / "shapes.json")
    assert loaded == shapes


def test_sides_do_not_hide_build_errors():
    with pytest.raises((GeometryError, BuildError)):
        build([Side(WALL - Translate(WALL, (0, 0)), "y_max")], SETTINGS)


def test_all_sides_take_one_intersection_and_no_second_cut(monkeypatch):
    calls = []
    for name in ("cut", "intersect"):
        original = getattr(gmsh.model.occ, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(gmsh.model.occ, name, staticmethod(counted))
    holes = [Disk((x, 1), 0.2) for x in (1, 2, 3)]
    named = build_sides(Difference(WALL, *holes), SETTINGS)
    assert all(named.sides.values())
    assert calls == ["cut", "intersect"]


def test_equal_sides_with_different_labels_and_order():
    wall = WALL - Disk((2, 1), 0.3)
    shapes = [Side(wall, "y_max", label="load"), wall, Side(wall, "y_max", label="top")]
    mesh = build(shapes, SETTINGS)
    entities = mesh.physical_group("load", 1).entities
    assert entities == mesh.physical_group("top", 1).entities
    np.testing.assert_allclose(_measure(mesh, entities), 4.0, rtol=RTOL)


def test_overlapping_sides_of_a_union_stay_whole_when_extruded():
    left, right = Rectangle((0, 0), 2, 1), Rectangle((1, 0), 2, 1)
    solid = Extrude(left | right, (0, 0, 1))
    for source in (left, right):
        mesh, entities = _built(Side(solid, "y_max", source=source))
        np.testing.assert_allclose(_measure(mesh, entities), 2.0, rtol=RTOL)
    named = build_sides(solid, SETTINGS)
    for source in (left, right):
        entities = named.sides[Side(solid, "y_max", source=source)]
        np.testing.assert_allclose(_measure(named.mesh, entities), 2.0, rtol=RTOL)


SOLID = Extrude(WALL, (0, 0, 1))
QUARTER = math.pi / 2


PARTS = [
    (WALL, "y_max", (1, 2.5), (1, 2, 0), (2.5, 2, 0)),
    (WALL, "x_max", (0.5, None), (4, 0.5, 0), (4, 2, 0)),
    (Polygon([(0, 0), (2, 0), (0, 1)]), "edge_2", (0, 0.25), (0, 0.75, 0), (0, 1, 0)),
    (Translate(WALL, (10, 5)), "y_max", (1, 2.5), (11, 7, 0), (12.5, 7, 0)),
    (Rotate(WALL, math.pi), "y_max", (1, 2.5), (-2.5, -2, 0), (-1, -2, 0)),
    (BLOCK, "z_max", ((0.2, 0.7), (1, None)), (0.2, 1, 3), (0.7, 2, 3)),
    (BLOCK, "y_min", ((0, None), (1, 2)), (0, 0, 1), (1, 0, 2)),
    (Disk((0, 0), 1), "edge", (0, QUARTER), (0, 0, 0), (1, 1, 0)),
    (Disk((0, 0), 1), "edge", (-QUARTER, 0), (0, -1, 0), (1, 0, 0)),
    (Extrude(Disk((0, 0), 1), (0, 0, 4)), "edge", ((0, QUARTER), (1, 2)), (0, 0, 1), (1, 1, 2)),
    (SOLID, "y_max", ((1, 2), (0.25, 0.5)), (1, 2, 0.25), (2, 2, 0.5)),
    (SOLID, "end", ((1, 2), (0.5, 1.5)), (1, 0.5, 1), (2, 1.5, 1)),
    (
        Revolve(PROFILE, math.pi, axis=(0, 1, 0)),
        "x_max",
        ((0.5, 1), (0, QUARTER)),
        (0, 0.5, -2),
        (2, 1, 0),
    ),
    (
        Revolve(PROFILE, -math.pi, axis=(0, 1, 0)),
        "x_max",
        ((0.5, 1), (QUARTER, None)),
        (-2, 0.5, 0),
        (0, 1, 2),
    ),
]


@pytest.mark.parametrize(("shape", "name", "part", "low", "high"), PARTS)
def test_part_is_measured_from_the_start_of_the_side(shape, name, part, low, high):
    mesh, entities = _built(Side(shape, name, part=part))
    np.testing.assert_allclose(_box_of(mesh, entities), [low, high], atol=1e-6)


def test_part_of_a_cylinder_side():
    side = Side(Cylinder((0, 0, 0), (0, 0, 2), 0.5), "side", part=((1, 2), (0.5, 1)))
    mesh, entities = _built(side, MeshSettings(element_size=0.1))
    np.testing.assert_allclose(_measure(mesh, entities), 0.25, rtol=CURVED_RTOL)
    low, high = _box_of(mesh, entities)
    np.testing.assert_allclose([low[2], high[2]], [0.5, 1], atol=1e-6)


def test_part_follows_the_side_and_is_measured_before_cuts():
    for width in (4, 6):
        wall = Rectangle((width, 3), width, 2) - Rectangle((width - 1, 0), 2, 10)
        mesh, entities = _built(Side(wall, "y_min", part=(0.5, 2)))
        np.testing.assert_allclose(
            _box_of(mesh, entities), [(width + 1, 3, 0), (width + 2, 3, 0)], atol=1e-6
        )


def test_part_and_whole_of_a_side_together():
    hole = Disk((2, 1), 0.3)
    solid = Extrude(WALL - hole, (0, 0, 1))
    shapes = [
        solid,
        Side(solid, "y_max", label="all"),
        Side(solid, "y_max", part=((1, 2), (0, 0.5)), label="low"),
        Side(solid, "y_max", part=((1, 2), (0.5, 1)), label="high"),
        Side(solid, "edge", source=hole, part=((0, QUARTER), (0, None)), label="rim"),
    ]
    mesh = build(shapes, MeshSettings(element_size=0.1))
    areas = {
        name: _measure(mesh, mesh.physical_group(name, 2).entities)
        for name in ("all", "low", "high", "rim")
    }
    np.testing.assert_allclose(
        [areas["all"], areas["low"], areas["high"]], [4, 0.5, 0.5], rtol=RTOL
    )
    np.testing.assert_allclose(areas["rim"], 0.3 * QUARTER, rtol=CURVED_RTOL)
    assert len(mesh.entities(dim=3)) == 1


@pytest.mark.parametrize(
    ("shape", "name", "part", "message"),
    [
        (WALL, "y_max", (1, 5), "from 1 to 5 is not on the side 'y_max', which is 4 long"),
        (WALL, "y_max", (-1, 1), "is not on the side"),
        (WALL, "y_max", (2, 1), "must end after 2"),
        (WALL, "y_max", (4, None), "must end after 4"),
        (WALL, "y_max", ((0, 1), (0, 1)), r"needs 1 pair\(s\)"),
        (BLOCK, "z_max", (0, 1), "must hold pairs"),
        (BLOCK, "z_max", ((0, 1),), r"needs 2 pair\(s\)"),
        (WALL, "y_max", 3, "must be a pair"),
        (WALL, "y_max", ("a", 1), "real number"),
        (Disk((0, 0), 1), "edge", (0, 7), "is not on the side"),
        (Sphere((0, 0, 0), 1), "surface", ((0, 1), (0, 1)), "cannot be divided"),
        (Line((0, 0), (1, 0)), "end", (0, 1), "is a point"),
    ],
)
def test_invalid_parts(shape, name, part, message):
    with pytest.raises(GeometryError, match=message):
        Side(shape, name, part=part)


def test_source_is_the_least_nested_of_equal_shapes():
    window = Rectangle((0.5, 0.5), 0.5, 0.5)
    second, third = Translate(window, (1, 0)), Translate(window, (2, 0))
    wall = Difference(WALL, window, second, third)
    for source, x in ((window, 0.5), (second, 1.5), (third, 2.5)):
        mesh, entities = _built(Side(wall, "x_min", source=source))
        np.testing.assert_allclose(_box_of(mesh, entities), [(x, 0.5, 0), (x, 1, 0)], atol=1e-6)
    named = build_sides(wall, SETTINGS)
    assert all(len(dimtags) == 1 for dimtags in named.sides.values())
    assert len(named.sides) == 16


def test_parts_survive_saving(tmp_path):
    shapes = [Side(WALL, "y_max", part=(1, None)), Side(BLOCK, "x_min", part=((0, 1), (1, 2.5)))]
    save_shapes(tmp_path / "shapes.json", shapes)
    loaded, _ = load_shapes(tmp_path / "shapes.json")
    assert loaded == shapes


def test_empty_boolean_names_its_label():
    part = Intersection(WALL, Rectangle((9, 9), 1, 1), label="bearing")
    with pytest.raises(GeometryError, match=r"Intersection \(label 'bearing'\) produced an empty"):
        build(part, SETTINGS)


def test_saved_part_is_always_a_list_of_pairs():
    data = shapes_to_dict(Side(WALL, "y_max", part=(0.2, 0.6)))
    node = data["nodes"][data["roots"][0]]
    assert node["part"] == [[0.2, 0.6]]
    node["part"] = [0.2, 0.6]
    with pytest.raises(ShapeFormatError, match=r"part: expected a list of \[from, to\] pairs"):
        shapes_from_dict(data)


@pytest.mark.parametrize(("shape", "name", "part", "low", "high"), PARTS)
def test_points_of_a_side_agree_with_its_parts(shape, name, part, low, high):
    side = Side(shape, name, part=part)
    ranges = [
        (start, direction.length if end is None else end)
        for (start, end), direction in zip(side.part, side.directions, strict=True)
    ]
    corners = [side.point_at(*ends) for ends in itertools.product(*ranges)]
    points = np.array([(p.x, p.y, p.z) for p in corners])
    np.testing.assert_allclose([points.min(axis=0), points.max(axis=0)], [low, high], atol=1e-9)


def test_directions_of_a_cylinder_side():
    side = Side(Cylinder((0, 0, 1), (0, 0, 3), 0.5), "side")
    assert side.directions == (SideDirection(2 * math.pi, is_angle=True), SideDirection(2.0))
    zero, up = side.point_at(0, 0), side.point_at(QUARTER, 1.5)
    np.testing.assert_allclose((zero.x, zero.y, zero.z), (0.5, 0, 1), atol=RTOL)
    np.testing.assert_allclose((up.x, up.y, up.z), (0, 0.5, 2.5), atol=RTOL)


def test_sides_without_directions():
    end = Side(Line((0, 0), (1, 2)), "end")
    assert end.directions == ()
    assert end.point_at() == Vec3(1, 2)
    surface = Side(Sphere((0, 0, 0), 1), "surface")
    assert surface.directions == ()
    with pytest.raises(GeometryError, match="no directions"):
        surface.point_at(0, 0)
    with pytest.raises(GeometryError, match=r"has 1 direction\(s\), got 2"):
        Side(WALL, "y_max").point_at(1, 2)
