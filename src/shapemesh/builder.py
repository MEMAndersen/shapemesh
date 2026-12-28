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

"""Gmsh build pipeline: shapes + settings -> a validated `Mesh`.

The pipeline validates shapes and settings, realizes them into a Gmsh model,
fragments overlapping entities to preserve labels, meshes, and reads the
entity-classified mesh back. Gmsh is imported lazily and a process-wide lock
serializes builds.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constants import GMSH_TERMINAL_SILENT, GMSH_TERMINAL_VERBOSE
from .errors import BuildError, GeometryError, ShapeMeshError
from .mesh import (
    _NODE_COUNT,
    ElementBlock,
    ElementType,
    EntityRecord,
    Mesh,
    MeshMetadata,
    NodeTable,
    PhysicalGroup,
)
from .settings import MeshSettings
from .shapes import Shape
from .sides import Side, realize_sides, sides_of

__all__ = ["SideMesh", "build", "build_sides"]

_LOCK = threading.RLock()

_RESERVED_OPTIONS = frozenset(
    {"General.Terminal", "Mesh.Algorithm", "Mesh.Algorithm3D", "Mesh.ElementOrder"}
)


def build(shapes: Shape | Sequence[Shape], settings: MeshSettings) -> Mesh:
    """Realize ``shapes`` with Gmsh and return the resulting `Mesh`.

    A single `Shape` is normalized to a one-element sequence. Each shape with a
    label becomes a physical group of the same name in the resulting mesh.

    Args:
        shapes: A shape or a sequence of shapes to mesh.
        settings: The mesh settings.

    Returns:
        The entity-classified mesh.

    Raises:
        GeometryError: If ``shapes`` is empty or contains a non-shape.
        ValueError: If an ``advanced`` option conflicts with an explicit
            setting.
        BuildError: If a Gmsh call fails.
        RuntimeError: If Gmsh must be initialized from a non-main thread.
    """
    mesh, _ = _build(_normalize_shapes(shapes), (), settings)
    return mesh


@dataclass(frozen=True, slots=True)
class SideMesh:
    """A mesh together with the sides that its entities belong to.

    Args:
        mesh: The mesh.
        sides: The ``(dim, tag)`` entities of every side of the shapes. A side that a boolean
            operation removed has none.
    """

    mesh: Mesh
    sides: Mapping[Side, tuple[tuple[int, int], ...]]

    def sides_at(self, dim: int, tag: int) -> tuple[Side, ...]:
        """Return the sides that entity ``(dim, tag)`` belongs to, possibly none.

        Args:
            dim: The dimension of the entity.
            tag: The tag of the entity.

        Returns:
            Each side that covers the entity. Shapes that touch or overlap can share one.
        """
        return tuple(side for side, dimtags in self.sides.items() if (dim, tag) in dimtags)


def build_sides(shapes: Shape | Sequence[Shape], settings: MeshSettings) -> SideMesh:
    """Mesh ``shapes`` like `build`, and find the named sides of every shape in the mesh.

    This answers which side an entity is on, for example to let a user pick a side in a view.
    The physical groups are those of `build`. Where a union joins two sides into one flat face
    or straight edge, this mesh keeps them apart.

    Args:
        shapes: A shape or a sequence of shapes to mesh.
        settings: The mesh settings.

    Returns:
        The mesh and the entities of each side.

    Raises:
        GeometryError: If ``shapes`` is empty or contains a non-shape.
        ValueError: If an ``advanced`` option conflicts with an explicit
            setting.
        BuildError: If a Gmsh call fails.
        RuntimeError: If Gmsh must be initialized from a non-main thread.
    """
    shape_list = _normalize_shapes(shapes)
    _validate_build(shape_list)
    sides = dict.fromkeys(side for shape in shape_list for side in sides_of(shape))
    mesh, found = _build(shape_list, tuple(sides), settings)
    return SideMesh(mesh, found)


def _build(
    shape_list: list[Shape], sides: Sequence[Side], settings: MeshSettings
) -> tuple[Mesh, dict[Side, tuple[tuple[int, int], ...]]]:
    """Run the pipeline in a Gmsh model of its own."""
    _validate_build(shape_list)
    _validate_settings(settings)

    with _LOCK:
        import gmsh

        owned = not gmsh.isInitialized()
        if owned:
            if threading.current_thread() is not threading.main_thread():
                raise RuntimeError(
                    "build() must be called from the main thread to initialize Gmsh; "
                    "initialize Gmsh on the main thread first, or use multiprocessing"
                )
            # Keep interruptible=True (the default) so Ctrl-C stops meshing
            # gracefully; this is also why initialization needs the main thread.
            gmsh.initialize()
            # Record Gmsh's messages so a BuildError can carry the full log. In a
            # caller-owned session the caller decides whether the logger runs.
            gmsh.logger.start()
        added = False
        saved_options: list[tuple[str, float | int | str]] = []
        previous_model = ""
        try:
            if not owned:
                saved_options = _snapshot_options(gmsh, settings)
                previous_model = gmsh.model.getCurrent()
            gmsh.model.add("shapemesh")
            added = True
            _apply_settings(gmsh, settings)
            return _build_mesh(gmsh, shape_list, sides, settings)
        except ShapeMeshError:
            raise
        except Exception as exc:
            raise BuildError(str(exc), _capture_log(gmsh)) from exc
        finally:
            if added:
                gmsh.model.remove()
            if owned:
                gmsh.logger.stop()
                gmsh.finalize()
            else:
                _restore_options(gmsh, saved_options)
                _restore_current_model(gmsh, previous_model)


def _normalize_shapes(shapes: Shape | Sequence[Shape]) -> list[Shape]:
    if isinstance(shapes, Shape):
        return [shapes]
    if isinstance(shapes, (str, bytes)):
        raise GeometryError("shapes must be a Shape or a sequence of Shape")
    return list(shapes)


def _validate_build(shapes: Sequence[Shape]) -> None:
    if not shapes:
        raise GeometryError("build requires at least one shape")
    for shape in shapes:
        if not isinstance(shape, Shape):
            raise GeometryError(f"build shapes must be Shape instances, got {type(shape).__name__}")


def _validate_settings(settings: MeshSettings) -> None:
    for name, _ in settings.advanced:
        if name in _RESERVED_OPTIONS:
            raise ValueError(f"advanced option {name!r} conflicts with an explicit setting")


def _configured_options(settings: MeshSettings) -> list[tuple[str, float | int | str]]:
    options: list[tuple[str, float | int | str]] = [
        (
            "General.Terminal",
            GMSH_TERMINAL_VERBOSE if settings.verbose else GMSH_TERMINAL_SILENT,
        ),
        ("Mesh.ElementOrder", settings.order),
    ]
    if settings.algorithm_2d is not None:
        options.append(("Mesh.Algorithm", int(settings.algorithm_2d)))
    if settings.algorithm_3d is not None:
        options.append(("Mesh.Algorithm3D", int(settings.algorithm_3d)))
    options.extend(settings.advanced)
    return options


def _apply_settings(gmsh: Any, settings: MeshSettings) -> None:
    for name, value in _configured_options(settings):
        if isinstance(value, str):
            gmsh.option.setString(name, value)
        else:
            gmsh.option.setNumber(name, value)


def _snapshot_options(gmsh: Any, settings: MeshSettings) -> list[tuple[str, float | int | str]]:
    saved: list[tuple[str, float | int | str]] = []
    for name, value in _configured_options(settings):
        if isinstance(value, str):
            previous = gmsh.option.getString(name)
        else:
            previous = gmsh.option.getNumber(name)
        saved.append((name, previous))
    return saved


def _restore_options(gmsh: Any, options: list[tuple[str, float | int | str]]) -> None:
    for name, value in options:
        if isinstance(value, str):
            gmsh.option.setString(name, value)
        else:
            gmsh.option.setNumber(name, value)


def _restore_current_model(gmsh: Any, name: str) -> None:
    if not name:
        return
    # The caller's model may already be gone; then there is nothing to restore.
    with contextlib.suppress(Exception):
        gmsh.model.setCurrent(name)


def _capture_log(gmsh: Any) -> str:
    try:
        lines = list(gmsh.logger.get())
    except Exception:
        lines = []
    try:
        last_error = gmsh.logger.getLastError()
    except Exception:
        last_error = ""
    if last_error and not any(last_error in line for line in lines):
        lines.append(last_error)
    return "\n".join(lines)


# -- pipeline --------------------------------------------------------------


def _build_mesh(
    gmsh: Any, shapes: Sequence[Shape], sides: Sequence[Side], settings: MeshSettings
) -> tuple[Mesh, dict[Side, tuple[tuple[int, int], ...]]]:
    occ = gmsh.model.occ
    label_map: dict[tuple[str, int], set[tuple[int, int]]] = {}
    live: list[tuple[int, int]] = []
    realized = {
        index: shape._realize(gmsh)
        for index, shape in enumerate(shapes)
        if not isinstance(shape, Side)
    }
    # The boundaries of the shapes are there now, so their sides can use them.
    first = {shapes[index]: dimtags for index, dimtags in reversed(realized.items())}
    by_operand: dict[Shape, list[Side]] = {}
    for side in (*(shape for shape in shapes if isinstance(shape, Side)), *sides):
        by_operand.setdefault(side.operand, []).append(side)
    found: dict[Side, list[tuple[int, int]]] = {}
    for operand, its_sides in by_operand.items():
        found |= realize_sides(gmsh, operand, its_sides, first.get(operand))

    for index, shape in enumerate(shapes):
        dimtags = shape._check_left(found[shape]) if isinstance(shape, Side) else realized[index]
        live.extend(dimtags)
        if shape.label is not None:
            label_map.setdefault((shape.label, shape.dimension), set()).update(dimtags)
    side_map = {side: set(found[side]) for side in sides}
    # Sides that coincide share entities.
    live = list(dict.fromkeys(live + [dimtag for side in sides for dimtag in found[side]]))

    occ.synchronize()
    if len(live) > 1:
        pieces = _fragment(gmsh, live)
        label_map = _remap(label_map, pieces)
        side_map = _remap(side_map, pieces)
    occ.synchronize()

    groups = _add_groups(gmsh, label_map)
    dim = gmsh.model.getDimension()
    if settings.element_size is not None:
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), settings.element_size)
    gmsh.model.mesh.generate(max(dim, 1))
    if settings.optimize and not (dim == 0 and settings.order > 1):
        gmsh.model.mesh.optimize("" if settings.order == 1 else "HighOrder")
    sides_out = {side: tuple(sorted(dimtags)) for side, dimtags in side_map.items()}
    return _read_mesh(gmsh, groups), sides_out


def _fragment(
    gmsh: Any, live: list[tuple[int, int]]
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Fragment all entities and return the pieces of each, in its own dimension."""
    occ = gmsh.model.occ
    _, outmap = occ.fragment(live, [], removeObject=True, removeTool=True)
    occ.synchronize()
    return {
        dimtag: [piece for piece in pieces if piece[0] == dimtag[0]]
        for dimtag, pieces in zip(live, outmap, strict=True)
    }


def _remap[Key](
    entities: dict[Key, set[tuple[int, int]]],
    pieces: dict[tuple[int, int], list[tuple[int, int]]],
) -> dict[Key, set[tuple[int, int]]]:
    """Replace the entities of each key by their pieces."""
    return {
        key: {piece for dimtag in dimtags for piece in pieces[dimtag]}
        for key, dimtags in entities.items()
    }


def _add_groups(
    gmsh: Any, label_map: dict[tuple[str, int], set[tuple[int, int]]]
) -> list[PhysicalGroup]:
    groups: list[PhysicalGroup] = []
    for label, dim in sorted(label_map):
        dimtags = sorted(label_map[(label, dim)])
        if not dimtags:
            continue
        tags = [tag for _, tag in dimtags]
        group_tag = gmsh.model.addPhysicalGroup(dim, tags, name=label)
        groups.append(PhysicalGroup(label, dim, group_tag, tuple(dimtags)))
    return groups


def _read_mesh(gmsh: Any, groups: list[PhysicalGroup]) -> Mesh:
    entities: list[EntityRecord] = []
    for dim in range(4):
        for _, tag in gmsh.model.getEntities(dim):
            bbox = tuple(gmsh.model.getBoundingBox(dim, tag))
            boundary = tuple(gmsh.model.getBoundary([(dim, tag)], oriented=True))
            entities.append(EntityRecord(dim, tag, bbox, boundary))

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    node_tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_arr = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    tag_to_index = {int(t): i for i, t in enumerate(node_tags)}
    entity_dim = np.full(len(node_tags), -1, dtype=np.int64)
    entity_tag = np.full(len(node_tags), -1, dtype=np.int64)
    for dim in range(4):
        for _, tag in gmsh.model.getEntities(dim):
            ent_tags, _, _ = gmsh.model.mesh.getNodes(dim, tag)
            for node_tag in ent_tags:
                idx = tag_to_index[int(node_tag)]
                entity_dim[idx] = dim
                entity_tag[idx] = tag

    blocks: list[ElementBlock] = []
    for dim in range(4):
        for _, tag in gmsh.model.getEntities(dim):
            types, elem_tags, node_tags = gmsh.model.mesh.getElements(dim, tag)
            for type_code, etags, ntags in zip(types, elem_tags, node_tags, strict=True):
                element_type = ElementType(int(type_code))
                k = _NODE_COUNT[element_type]
                conn = np.asarray(ntags, dtype=np.int64).reshape(-1, k)
                blocks.append(
                    ElementBlock(dim, tag, element_type, np.asarray(etags, dtype=np.int64), conn)
                )

    model_dim = gmsh.model.getDimension()
    version = gmsh.option.getString("General.Version")
    metadata = MeshMetadata(dim=model_dim, msh_version="4.1", gmsh_version=version, source=None)
    return Mesh(
        NodeTable(node_tags_arr, coords_arr, entity_dim, entity_tag),
        tuple(blocks),
        tuple(entities),
        tuple(groups),
        metadata,
    )
