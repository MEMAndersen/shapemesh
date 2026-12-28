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

"""JSON save and load for shape graphs and mesh settings.

A shape graph is stored as a flat table of nodes keyed by id. Each node is one
shape with a ``"type"`` discriminator (the class name) and its dataclass fields.
Child shapes (``operand``, ``guide``, ``operands``, ``segments``) are stored as
the ids of their nodes, so adding or removing a node leaves every other
reference valid. Equal subshapes are stored once.

Loading calls each shape's constructor, so a loaded graph passes the same
validation as one built in code. See ``docs/serialization.md`` for the format.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from graphlib import CycleError, TopologicalSorter
from pathlib import Path as FsPath
from typing import Any

from .errors import GeometryError, LabelError, ShapeFormatError
from .settings import Algorithm2D, Algorithm3D, MeshSettings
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
from .sides import Side

__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "load_shapes",
    "save_shapes",
    "shapes_from_dict",
    "shapes_to_dict",
]

FORMAT_NAME = "shapemesh.shapes"
"""Value of the top-level ``"format"`` key."""

FORMAT_VERSION = "1.0"
"""Version written by `save_shapes`. Readers accept the same major version and a
minor version up to this one."""

_SHAPE_TYPES: dict[str, type[Shape]] = {
    cls.__name__: cls
    for cls in (
        Point,
        Line,
        Polyline,
        Circle,
        Ellipse,
        CircleArc,
        Path,
        Polygon,
        Rectangle,
        Disk,
        EllipticalDisk,
        Sphere,
        Box,
        Cylinder,
        Union,
        Intersection,
        Difference,
        Translate,
        Rotate,
        Extrude,
        Revolve,
        ExtrudeAlong,
        Side,
    )
}

# Fields that hold child shapes. Every other field is plain data that the
# shape constructors coerce and validate themselves.
_REF_FIELDS = frozenset({"operand", "guide"})
_OPTIONAL_REF_FIELDS = frozenset({"source"})
_REF_SEQUENCE_FIELDS = frozenset({"operands", "segments"})

# Ids are plain words, so they can be used in paths such as JSON Pointers unescaped.
_NODE_ID = re.compile(r"[A-Za-z0-9_-]+")

_SETTINGS_FIELDS = frozenset(f.name for f in dataclasses.fields(MeshSettings))


# -- encoding -----------------------------------------------------------------


def shapes_to_dict(
    shapes: Shape | Sequence[Shape], settings: MeshSettings | None = None
) -> dict[str, Any]:
    """Encode a shape graph, and optionally its mesh settings, as JSON-ready data.

    Args:
        shapes: A shape or a sequence of root shapes, as passed to `build`.
        settings: Mesh settings to store with the shapes, or ``None``.

    Returns:
        A dict of plain ``str``/``int``/``float``/``bool``/``None``/``list``/``dict``
        values with the keys ``format``, ``format_version``, ``nodes``,
        ``roots`` and, when ``settings`` is given, ``settings``. ``nodes`` maps
        the ids ``"n1"``, ``"n2"``, ... to shapes, children before parents.

    Raises:
        GeometryError: If ``shapes`` contains a non-shape.
    """
    roots_in = [shapes] if isinstance(shapes, Shape) else list(shapes)
    encoder = _Encoder()
    roots = [encoder.ref(shape) for shape in roots_in]
    data: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "nodes": encoder.nodes,
        "roots": roots,
    }
    if settings is not None:
        data["settings"] = _settings_to_dict(settings)
    return data


class _Encoder:
    """Post-order node table builder with value-based deduplication."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._ids: dict[Shape, str] = {}

    def ref(self, shape: object) -> str:
        if not isinstance(shape, Shape) or type(shape).__name__ not in _SHAPE_TYPES:
            raise GeometryError(f"cannot save {type(shape).__name__}; expected a shapemesh shape")
        existing = self._ids.get(shape)
        if existing is not None:
            return existing
        node: dict[str, Any] = {"type": type(shape).__name__}
        for field in dataclasses.fields(shape):
            node[field.name] = self._value(getattr(shape, field.name))
        node_id = f"n{len(self.nodes) + 1}"
        self.nodes[node_id] = node
        self._ids[shape] = node_id
        return node_id

    def _value(self, value: object) -> Any:
        if isinstance(value, Shape):
            return self.ref(value)
        if isinstance(value, Vec3):
            return [value.x, value.y, value.z]
        if isinstance(value, tuple):
            return [self._value(item) for item in value]
        return value


def _settings_to_dict(settings: MeshSettings) -> dict[str, Any]:
    return {
        "element_size": settings.element_size,
        "order": settings.order,
        "optimize": settings.optimize,
        "verbose": settings.verbose,
        "algorithm_2d": None if settings.algorithm_2d is None else settings.algorithm_2d.name,
        "algorithm_3d": None if settings.algorithm_3d is None else settings.algorithm_3d.name,
        "advanced": [[name, value] for name, value in settings.advanced],
    }


# -- decoding -----------------------------------------------------------------


def shapes_from_dict(data: Mapping[str, Any]) -> tuple[list[Shape], MeshSettings | None]:
    """Decode data written by `shapes_to_dict`.

    Args:
        data: The decoded JSON document.

    Returns:
        The root shapes in saved order, and the saved settings or ``None``.

    Raises:
        ShapeFormatError: If the document is malformed, has an unsupported
            version, names an unknown shape type, has a missing or circular
            reference, or holds a node or setting that fails validation. The
            message names the node id and type.
    """
    if not isinstance(data, Mapping):
        raise ShapeFormatError(f"expected a JSON object, got {type(data).__name__}")
    if data.get("format") != FORMAT_NAME:
        raise ShapeFormatError(f"format must be {FORMAT_NAME!r}, got {data.get('format')!r}")
    _check_version(data.get("format_version"))
    nodes_in = data.get("nodes")
    roots_in = data.get("roots")
    if not isinstance(nodes_in, Mapping):
        raise ShapeFormatError("'nodes' must be an object that maps ids to shapes")
    if not isinstance(roots_in, list):
        raise ShapeFormatError("'roots' must be a list")

    graph = {node_id: _node_refs(node_id, node, nodes_in) for node_id, node in nodes_in.items()}
    root_ids = [_check_ref(ref, nodes_in, "roots") for ref in roots_in]
    try:
        order = list(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        path = " -> ".join(exc.args[1])
        raise ShapeFormatError(f"nodes reference each other in a circle: {path}") from exc
    nodes: dict[str, Shape] = {}
    for node_id in order:
        nodes[node_id] = _decode_node(node_id, nodes_in[node_id], nodes)
    roots = [nodes[node_id] for node_id in root_ids]

    settings_in = data.get("settings")
    settings = None if settings_in is None else _settings_from_dict(settings_in)
    return roots, settings


def _check_version(version: object) -> None:
    supported_major, supported_minor = (int(part) for part in FORMAT_VERSION.split("."))
    if not isinstance(version, str):
        raise ShapeFormatError(f"format_version must be a string, got {version!r}")
    parts = version.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ShapeFormatError(f"format_version must look like 'MAJOR.MINOR', got {version!r}")
    major, minor = int(parts[0]), int(parts[1])
    if major != supported_major or minor > supported_minor:
        raise ShapeFormatError(
            f"format_version {version} is not supported; this shapemesh reads "
            f"{supported_major}.0 to {FORMAT_VERSION}"
        )


def _check_ref(ref: object, nodes: Mapping[str, Any], where: str) -> str:
    if not isinstance(ref, str):
        raise ShapeFormatError(f"{where}: reference must be a node id (a string), got {ref!r}")
    if ref not in nodes:
        raise ShapeFormatError(f"{where}: no node has the id {ref!r}")
    return ref


def _node_type(node_id: str, node: object) -> tuple[str, type[Shape], Mapping[str, Any]]:
    """Check a node's id and type; return its name for messages, class and content."""
    if not isinstance(node_id, str) or _NODE_ID.fullmatch(node_id) is None:
        raise ShapeFormatError(
            f"node id {node_id!r} must be a non-empty string of letters, digits, '_' and '-'"
        )
    where = f"node {node_id}"
    if not isinstance(node, Mapping):
        raise ShapeFormatError(f"{where}: expected an object, got {type(node).__name__}")
    type_name = node.get("type")
    cls = _SHAPE_TYPES.get(type_name) if isinstance(type_name, str) else None
    if cls is None:
        known = ", ".join(sorted(_SHAPE_TYPES))
        raise ShapeFormatError(f"{where}: unknown shape type {type_name!r}; known types: {known}")
    return f"{where} ({type_name})", cls, node


def _node_refs(node_id: str, node: object, nodes: Mapping[str, Any]) -> list[str]:
    """Ids of a node's children, checked to exist."""
    where, _, content = _node_type(node_id, node)

    def refs() -> Iterator[str]:
        for key, value in content.items():
            if key in _REF_FIELDS or (key in _OPTIONAL_REF_FIELDS and value is not None):
                yield _check_ref(value, nodes, f"{where}.{key}")
            elif key in _REF_SEQUENCE_FIELDS:
                if not isinstance(value, list):
                    raise ShapeFormatError(f"{where}.{key}: expected a list of node ids")
                for ref in value:
                    yield _check_ref(ref, nodes, f"{where}.{key}")

    return list(refs())


def _decode_node(node_id: str, node: object, done: Mapping[str, Shape]) -> Shape:
    """Build one shape; `_node_refs` has checked its references, and ``done`` holds them."""
    where, cls, content = _node_type(node_id, node)
    kwargs: dict[str, Any] = {}
    for key, value in content.items():
        if key == "type":
            continue
        if key in _REF_FIELDS:
            kwargs[key] = done[value]
        elif key in _OPTIONAL_REF_FIELDS:
            kwargs[key] = None if value is None else done[value]
        elif key in _REF_SEQUENCE_FIELDS:
            kwargs[key] = tuple(done[ref] for ref in value)
        elif key == "part" and value is not None:
            # The constructor also takes a single pair, but a file has one form only.
            if not isinstance(value, list) or not all(isinstance(pair, list) for pair in value):
                raise ShapeFormatError(f"{where}.part: expected a list of [from, to] pairs")
            kwargs[key] = value
        elif key in ("points", "side_names") and isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    try:
        return cls(**kwargs)
    except (GeometryError, LabelError, TypeError, ValueError) as exc:
        raise ShapeFormatError(f"{where}: {exc}") from exc


def _settings_from_dict(data: object) -> MeshSettings:
    if not isinstance(data, Mapping):
        raise ShapeFormatError(f"settings: expected an object, got {type(data).__name__}")
    unknown = set(data) - _SETTINGS_FIELDS
    if unknown:
        raise ShapeFormatError(f"settings: unknown keys {sorted(unknown)}")
    kwargs: dict[str, Any] = dict(data)
    try:
        for key, enum in (("algorithm_2d", Algorithm2D), ("algorithm_3d", Algorithm3D)):
            name = kwargs.get(key)
            if name is not None:
                kwargs[key] = enum[name] if isinstance(name, str) else name
        advanced = kwargs.get("advanced")
        if isinstance(advanced, list):
            kwargs["advanced"] = tuple(
                tuple(pair) if isinstance(pair, list) else pair for pair in advanced
            )
        return MeshSettings(**kwargs)
    except KeyError as exc:
        raise ShapeFormatError(f"settings: unknown algorithm name {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise ShapeFormatError(f"settings: {exc}") from exc


# -- files --------------------------------------------------------------------


def save_shapes(
    path: str | FsPath,
    shapes: Shape | Sequence[Shape],
    settings: MeshSettings | None = None,
) -> None:
    """Write a shape graph, and optionally its mesh settings, to a JSON file.

    Args:
        path: Destination file, conventionally ``*.json``.
        shapes: A shape or a sequence of root shapes, as passed to `build`.
        settings: Mesh settings to store with the shapes, or ``None``.

    Raises:
        GeometryError: If ``shapes`` contains a non-shape.
        OSError: If the file cannot be written.
    """
    data = shapes_to_dict(shapes, settings)
    text = json.dumps(data, indent=2, allow_nan=False)
    FsPath(path).write_text(text + "\n", encoding="utf-8")


def load_shapes(path: str | FsPath) -> tuple[list[Shape], MeshSettings | None]:
    """Read a shape graph written by `save_shapes`.

    Args:
        path: Source file.

    Returns:
        The root shapes in saved order, and the saved settings or ``None``.

    Raises:
        ShapeFormatError: If the file is not valid JSON or not a valid shape
            document (see `shapes_from_dict`).
        OSError: If the file cannot be read.
    """
    text = FsPath(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ShapeFormatError(f"invalid JSON: {exc}") from exc
    return shapes_from_dict(data)
