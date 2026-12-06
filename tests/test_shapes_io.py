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

import json
import math

import pytest

import shapemesh
from shapemesh import (
    Algorithm2D,
    Algorithm3D,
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
    MeshSettings,
    Path,
    Point,
    Polygon,
    Polyline,
    Rectangle,
    Revolve,
    Rotate,
    Shape,
    ShapeFormatError,
    Sphere,
    Translate,
    Union,
    build,
    load_shapes,
    save_shapes,
    shapes_from_dict,
    shapes_to_dict,
)


def _guide() -> Path:
    line = Line((0, 0, 0), (0, 0, 2))
    arc = CircleArc((0.5, 0, 2), (0, 0, 2), math.pi / 2, normal=(0, 1, 0))
    tail = Line((0.5, 0, 2.5), (1.0, 0, 2.5))
    return Path(line, arc, tail, label="guide")


def _one_of_each() -> list[Shape]:
    box = Box((0, 0, 0), 1, 2, 3, label="box")
    return [
        Point((1, 2, 3), label="p"),
        Line((0, 0), (1, 0.1)),
        Polyline([(0, 0), (1, 0), (1, 1)], label="pl"),
        Circle((0, 0, 1), 0.5, normal=(0, 1, 1)),
        Ellipse((0, 0), 2, 1, normal=(0, 0, 10), x_axis=(0, 5, 0)),
        Ellipse((0, 0), 2, 1),
        CircleArc((0, 0, 0), (1, 0, 0), -math.pi / 3, label="arc"),
        _guide(),
        Polygon([(0, 0), (2, 0), (1, 1.5)]),
        Rectangle((0.1, 0.2), 4.0, 2.0, label="beam"),
        Disk((0, 0, 0), 1.0 / 3.0),
        EllipticalDisk((0, 0), 2, 1, x_axis=(1, 1, 0)),
        Sphere((1, 1, 1), 0.25),
        box,
        Cylinder((0, 0, 0), (0, 0, 5), 0.3),
        Union(box, Sphere((0, 0, 0), 1), label="u"),
        Intersection(box, Sphere((0, 0, 0), 1)),
        Difference(box, Cylinder((0.5, 0.5, -1), (0.5, 0.5, 4), 0.1), label="d"),
        Translate(box, (1, 0, 0), label="moved"),
        Rotate(box, 0.7, pivot=(1, 2, 3), axis=(0, 1, 0)),
        Extrude(Rectangle((0, 0), 1, 1), (0, 0, 2), label="ext"),
        Revolve(Rectangle((1, 0), 1, 1), math.pi, axis=(0, 1, 0)),
        ExtrudeAlong(Disk((0, 0, 0), 0.1), _guide(), label="bar"),
    ]


def test_every_public_shape_type_is_covered():
    public = {
        name
        for name in shapemesh.__all__
        if isinstance(getattr(shapemesh, name), type)
        and issubclass(getattr(shapemesh, name), Shape)
        and name != "Shape"
    }
    assert {type(shape).__name__ for shape in _one_of_each()} == public


def test_round_trip_is_exact():
    shapes = _one_of_each()
    roots, settings = shapes_from_dict(json.loads(json.dumps(shapes_to_dict(shapes))))
    assert roots == shapes
    assert [type(r) for r in roots] == [type(s) for s in shapes]
    assert settings is None


def test_round_trip_through_file(tmp_path):
    shapes = _one_of_each()
    settings = MeshSettings(
        element_size=0.1,
        order=2,
        optimize=False,
        algorithm_2d=Algorithm2D.FRONTAL_DELAUNAY,
        algorithm_3d=Algorithm3D.HXT,
        advanced=(("Mesh.Smoothing", 3), ("Mesh.ScalingFactor", 1.5), ("General.Tag", "x")),
    )
    path = tmp_path / "model.json"
    save_shapes(path, shapes, settings)
    roots, loaded = load_shapes(path)
    assert roots == shapes
    assert loaded == settings


def test_single_shape_is_one_root():
    box = Box((0, 0, 0), 1, 1, 1, label="b")
    data = shapes_to_dict(box)
    assert data["roots"] == [0]
    assert shapes_from_dict(data)[0] == [box]


def test_equal_subshapes_are_stored_once():
    box = Box((0, 0, 0), 1, 1, 1)
    same = Box((0, 0, 0), 1, 1, 1)
    data = shapes_to_dict([Translate(box, (1, 0, 0)), Rotate(same, 1.0), box])
    assert sum(node["type"] == "Box" for node in data["nodes"]) == 1
    assert data["roots"][2] == 0


def test_children_come_before_parents():
    data = shapes_to_dict(_one_of_each())
    for index, node in enumerate(data["nodes"]):
        for key in ("operand", "guide"):
            if key in node:
                assert node[key] < index
        for key in ("operands", "segments"):
            for ref in node.get(key, []):
                assert ref < index


def test_operand_labels_are_kept():
    shape = Union(Box((0, 0, 0), 1, 1, 1, label="a"), Box((2, 0, 0), 1, 1, 1, label="b"))
    (loaded,), _ = shapes_from_dict(shapes_to_dict(shape))
    assert isinstance(loaded, Union)
    assert [op.label for op in loaded.operands] == ["a", "b"]


def test_document_layout():
    data = shapes_to_dict(Rectangle((0, 0), 4, 2, label="beam"), MeshSettings())
    assert data == {
        "format": "shapemesh.shapes",
        "format_version": "1.0",
        "nodes": [
            {
                "type": "Rectangle",
                "label": "beam",
                "origin": [0.0, 0.0, 0.0],
                "dx": 4.0,
                "dy": 2.0,
            }
        ],
        "roots": [0],
        "settings": {
            "element_size": None,
            "order": 1,
            "optimize": True,
            "verbose": False,
            "algorithm_2d": None,
            "algorithm_3d": None,
            "advanced": [],
        },
    }


def test_loaded_mesh_matches_original():
    shapes = [Rectangle((0, 0), 2, 1, label="slab"), Line((0, 0), (2, 0), label="edge")]
    settings = MeshSettings(element_size=0.5)
    roots, loaded = shapes_from_dict(shapes_to_dict(shapes, settings))
    assert loaded is not None
    original = build(shapes, settings)
    rebuilt = build(roots, loaded)
    assert rebuilt.nodes.coords.shape == original.nodes.coords.shape
    assert {(g.name, g.dim) for g in rebuilt.groups} == {(g.name, g.dim) for g in original.groups}


def test_save_rejects_non_shapes():
    with pytest.raises(shapemesh.GeometryError):
        shapes_to_dict(["not a shape"])  # type: ignore[list-item]


def _doc(nodes, roots=(0,), **extra):
    return {
        "format": "shapemesh.shapes",
        "format_version": "1.0",
        "nodes": nodes,
        "roots": list(roots),
    } | extra


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ([], "JSON object"),
        ({"format": "other"}, "format must be"),
        (_doc([]) | {"format_version": "2.0"}, "not supported"),
        (_doc([]) | {"format_version": "1.9"}, "not supported"),
        (_doc([]) | {"format_version": 1}, "must be a string"),
        (_doc([]) | {"format_version": "1"}, "MAJOR.MINOR"),
        (_doc({}), "'nodes' must be a list"),
        (_doc([], roots=()) | {"roots": None}, "'roots' must be a list"),
        (_doc([{"type": "Torus"}]), r"node 0: unknown shape type 'Torus'"),
        (_doc(["box"]), "node 0: expected an object"),
        (_doc([{"type": "Sphere", "center": [0, 0, 0], "radius": -1}]), r"node 0 \(Sphere\)"),
        (_doc([{"type": "Sphere", "center": [0, 0, 0]}]), r"node 0 \(Sphere\)"),
        (
            _doc([{"type": "Sphere", "center": [0, 0, 0], "radius": 1, "colour": "red"}]),
            r"node 0 \(Sphere\)",
        ),
        (_doc([{"type": "Sphere", "center": [0, 0, 0], "radius": 1, "label": 'a"b'}]), "quotes"),
        (_doc([{"type": "Translate", "operand": 0, "offset": [1, 0, 0]}]), "earlier node"),
        (
            _doc([{"type": "Point", "coord": [0, 0]}, {"type": "Union", "operands": [0, True]}]),
            "earlier node",
        ),
        (_doc([{"type": "Union", "operands": 0}]), "list of node references"),
        (_doc([{"type": "Point", "coord": [0, 0]}], roots=(1,)), "roots"),
        (_doc([], roots=()) | {"settings": []}, "settings: expected an object"),
        (_doc([], roots=()) | {"settings": {"size": 1}}, "unknown keys"),
        (_doc([], roots=()) | {"settings": {"algorithm_2d": "FAST"}}, "unknown algorithm"),
        (_doc([], roots=()) | {"settings": {"order": 9}}, "settings: order"),
    ],
)
def test_malformed_documents_raise(data, match):
    with pytest.raises(ShapeFormatError, match=match):
        shapes_from_dict(data)


def test_invalid_json_file_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ShapeFormatError, match="invalid JSON"):
        load_shapes(path)


def test_older_minor_version_is_accepted():
    data = _doc([{"type": "Point", "coord": [0, 0, 0]}]) | {"format_version": "1.0"}
    assert shapes_from_dict(data)[0] == [Point((0, 0, 0))]
