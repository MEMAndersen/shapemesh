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

"""shapemesh — a Python geometry and meshing library powered by Gmsh."""

from __future__ import annotations

from .builder import SideMesh, build, build_sides
from .embedding import (
    PointHost,
    PointHosts,
    PointHostTable,
    Segment,
    SegmentHost,
    SegmentHostTable,
    Segments,
    locate_points,
    segment_polylines,
)
from .errors import (
    BuildError,
    GeometryError,
    LabelError,
    MeshFormatError,
    ShapeFormatError,
    ShapeMeshError,
)
from .mesh import (
    BlockSlice,
    ElementBlock,
    ElementType,
    EntityRecord,
    Mesh,
    MeshMetadata,
    NodeTable,
    PhysicalGroup,
    TypeBlockView,
)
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
    Vec3Like,
)
from .shapes_io import load_shapes, save_shapes, shapes_from_dict, shapes_to_dict
from .sides import Side, SideDirection, side_names, sides_of

# Hatchling reads this value; keep it as the single source of truth.
__version__ = "0.4.0"

__all__ = [
    "Algorithm2D",
    "Algorithm3D",
    "BlockSlice",
    "Box",
    "BuildError",
    "Circle",
    "CircleArc",
    "Cylinder",
    "Difference",
    "Disk",
    "ElementBlock",
    "ElementType",
    "Ellipse",
    "EllipticalDisk",
    "EntityRecord",
    "Extrude",
    "ExtrudeAlong",
    "GeometryError",
    "Intersection",
    "LabelError",
    "Line",
    "Mesh",
    "MeshFormatError",
    "MeshMetadata",
    "MeshSettings",
    "NodeTable",
    "Path",
    "PhysicalGroup",
    "Point",
    "PointHost",
    "PointHostTable",
    "PointHosts",
    "Polygon",
    "Polyline",
    "Rectangle",
    "Revolve",
    "Rotate",
    "Segment",
    "SegmentHost",
    "SegmentHostTable",
    "Segments",
    "Shape",
    "ShapeFormatError",
    "ShapeMeshError",
    "Side",
    "SideDirection",
    "SideMesh",
    "Sphere",
    "Translate",
    "TypeBlockView",
    "Union",
    "Vec3",
    "Vec3Like",
    "build",
    "build_sides",
    "load_shapes",
    "locate_points",
    "save_shapes",
    "segment_polylines",
    "shapes_from_dict",
    "shapes_to_dict",
    "side_names",
    "sides_of",
]
