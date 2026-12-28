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
    Side,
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
        Side(Difference(box, Sphere((0, 0, 0), 0.5)), "surface", source=Sphere((0, 0, 0), 0.5)),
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
    assert data["roots"] == ["n1"]
    assert shapes_from_dict(data)[0] == [box]


def test_equal_subshapes_are_stored_once():
    box = Box((0, 0, 0), 1, 1, 1)
    same = Box((0, 0, 0), 1, 1, 1)
    data = shapes_to_dict([Translate(box, (1, 0, 0)), Rotate(same, 1.0), box])
    assert sum(node["type"] == "Box" for node in data["nodes"].values()) == 1
    assert data["roots"][2] == "n1"


def test_children_come_before_parents():
    data = shapes_to_dict(_one_of_each())
    seen = set()
    for node_id, node in data["nodes"].items():
        for key in ("operand", "guide"):
            if key in node:
                assert node[key] in seen
        for key in ("operands", "segments"):
            assert seen.issuperset(node.get(key, []))
        seen.add(node_id)


def test_node_order_does_not_matter():
    shapes = _one_of_each()
    data = shapes_to_dict(shapes)
    data["nodes"] = dict(reversed(data["nodes"].items()))
    assert shapes_from_dict(data)[0] == shapes


def test_ids_stay_valid_when_a_node_is_added_or_edited():
    cut = Difference(Rectangle((0, 0), 6, 2), Disk((3, 1), 0.5), label="beam")
    data = shapes_to_dict(cut)
    data["nodes"] = {"my-line_1": {"type": "Line", "start": [0, 2], "end": [6, 2]}} | data["nodes"]
    data["roots"].insert(0, "my-line_1")
    data["nodes"]["n1"]["dy"] = 3.0
    line, edited = shapes_from_dict(data)[0]
    assert line == Line((0, 2), (6, 2))
    assert edited == Difference(Rectangle((0, 0), 6, 3), Disk((3, 1), 0.5), label="beam")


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
        "nodes": {
            "n1": {
                "type": "Rectangle",
                "label": "beam",
                "origin": [0.0, 0.0, 0.0],
                "dx": 4.0,
                "dy": 2.0,
            }
        },
        "roots": ["n1"],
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


def _doc(nodes, roots=("n1",), **extra):
    if isinstance(nodes, list):
        nodes = {f"n{i}": node for i, node in enumerate(nodes, start=1)}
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
        (_doc([]) | {"nodes": []}, "'nodes' must be an object"),
        (_doc([], roots=()) | {"roots": None}, "'roots' must be a list"),
        (_doc([{"type": "Torus"}]), r"node n1: unknown shape type 'Torus'"),
        (_doc(["box"]), "node n1: expected an object"),
        (_doc([{"type": "Sphere", "center": [0, 0, 0], "radius": -1}]), r"node n1 \(Sphere\)"),
        (_doc([{"type": "Sphere", "center": [0, 0, 0]}]), r"node n1 \(Sphere\)"),
        (
            _doc([{"type": "Sphere", "center": [0, 0, 0], "radius": 1, "colour": "red"}]),
            r"node n1 \(Sphere\)",
        ),
        (_doc([{"type": "Sphere", "center": [0, 0, 0], "radius": 1, "label": 'a"b'}]), "quotes"),
        (_doc([{"type": "Translate", "operand": 0, "offset": [1, 0, 0]}]), "must be a node id"),
        (_doc([{"type": "Translate", "operand": "n9", "offset": [1, 0, 0]}]), "no node has the id"),
        (_doc([{"type": "Translate", "operand": "n1", "offset": [1, 0, 0]}]), "circle: n1 -> n1"),
        (
            _doc(
                [
                    {"type": "Translate", "operand": "n2", "offset": [1, 0, 0]},
                    {"type": "Translate", "operand": "n1", "offset": [1, 0, 0]},
                ]
            ),
            "in a circle",
        ),
        (_doc({"a/b": {"type": "Point", "coord": [0, 0]}}), "node id 'a/b' must be"),
        (_doc({"": {"type": "Point", "coord": [0, 0]}}), "node id '' must be"),
        (
            _doc([{"type": "Point", "coord": [0, 0]}, {"type": "Union", "operands": ["n1", True]}]),
            "must be a node id",
        ),
        (_doc([{"type": "Union", "operands": 0}]), "list of node ids"),
        (_doc([{"type": "Point", "coord": [0, 0]}], roots=("n2",)), "roots: no node has the id"),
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
