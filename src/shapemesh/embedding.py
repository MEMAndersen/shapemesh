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

"""Locate points and split polylines by the host elements they cross.

The functions here embed geometry that is not part of the mesh (reinforcement bars,
monitoring points) into host elements: `locate_points` finds the elements containing each
point, and `segment_polylines` splits polylines into segments that each lie in one host
element, or in several where a segment runs along a shared element boundary.

Hosts are treated as straight-sided: only corner nodes are used, so higher-order elements
with curved edges are approximated by their corner geometry. Triangles and tetrahedra are
exact. Quadrilaterals and hexahedra are clipped as two triangles and six tetrahedra, which
is exact when their faces are planar, and their parametric coordinates come from a
Gauss-Newton inversion of the bilinear or trilinear corner map.

Parametric coordinates follow the Gmsh reference elements: ``(0, 0)``, ``(1, 0)``,
``(0, 1)`` for triangles, ``[-1, 1]^2`` for quadrilaterals, the unit tetrahedron, and
``[-1, 1]^3`` for hexahedra. They are padded with zeros to three components.

Everything is vectorized with numpy. A uniform grid of cells about one element in size
finds candidate pairs; each polyline piece visits only the cells it actually crosses.

Results come in three views of the same data:

- Objects for reading and scripting: ``segments[i]`` is a `Segment` whose ``hosts`` are
  `SegmentHost` records with the element tag, its node rows and the parametric coordinates
  (as many as the element has dimensions). ``located[i]`` gives `PointHost` records.
- Tables per element type for vectorized code: ``segments.by_type()`` and
  ``located.by_type()``, like `Mesh.blocks_by_type`.
- The flat arrays the tables and objects are built from (``host_offsets``, ``host_rows``,
  and so on), one entry per segment or point and one per host.

Examples:
    >>> segments = segment_polylines(mesh, [Line((0, 0.1), (4, 0.1))], hosts="beam")
    >>> for host in segments[0].hosts:
    ...     print(host.tag, host.xi_start, host.xi_end)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .mesh import ElementType, Mesh
from .shapes import Line, Polyline

__all__ = [
    "PointHost",
    "PointHostTable",
    "PointHosts",
    "Segment",
    "SegmentHost",
    "SegmentHostTable",
    "Segments",
    "locate_points",
    "segment_polylines",
]

type Hosts = Mapping[ElementType, ArrayLike | None] | str | Sequence[str]
"""Host elements: rows per element type, or one or more physical group names."""

type PolylineLike = ArrayLike | Line | Polyline
"""A polyline: a ``Line``, a ``Polyline``, or a point array of shape ``(n, 3)`` or ``(n, 2)``."""

_FAMILY: dict[ElementType, str] = {
    ElementType.TRI3: "tri",
    ElementType.TRI6: "tri",
    ElementType.QUAD4: "quad",
    ElementType.QUAD8: "quad",
    ElementType.QUAD9: "quad",
    ElementType.TET4: "tet",
    ElementType.TET10: "tet",
    ElementType.HEX8: "hex",
    ElementType.HEX20: "hex",
    ElementType.HEX27: "hex",
}
_CORNERS = {"tri": 3, "quad": 4, "tet": 4, "hex": 8}
_DIM = {"tri": 2, "quad": 2, "tet": 3, "hex": 3}
_SPLIT: dict[str, tuple[tuple[int, ...], ...]] = {
    "tri": ((0, 1, 2),),
    "quad": ((0, 1, 2), (0, 2, 3)),
    "tet": ((0, 1, 2, 3),),
    # Six tetrahedra around the diagonal 0-6.
    "hex": (
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
        (0, 5, 1, 6),
    ),
}
_QUAD_REF = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
_HEX_REF = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)
_K = 5  # affine constraints per sub-simplex: 4 for a tetrahedron, 3 + 2 for a triangle
_NEWTON_STEPS = 8
_PAIR_BATCH = 4_000_000
_CELL_FACTOR = 0.5  # grid cell size relative to the median element box size


@dataclass(frozen=True, slots=True, eq=False)
class SegmentHost:
    """One host element of a segment.

    Args:
        type: The host element type.
        row: Row of the host in ``mesh.blocks_by_type()[type]``.
        tag: The host element tag.
        connectivity: The host's zero-based node rows, shape ``(k,)``.
        xi_start: Parametric coordinates of the segment start in the host, shape ``(dim,)``.
        xi_end: Parametric coordinates of the segment end in the host, shape ``(dim,)``.
    """

    type: ElementType
    row: int
    tag: int
    connectivity: np.ndarray
    xi_start: np.ndarray
    xi_end: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Segment:
    """A straight part of a polyline that lies in one host element, or in several where it
    runs along a boundary they share.

    Args:
        index: Position of the segment in its `Segments`.
        polyline: Index of the input polyline.
        label: The label of the input shape, or ``None`` (always ``None`` for point arrays).
        piece: Index of the straight piece within the polyline.
        t: Piece parameters of the start and end, shape ``(2,)``.
        start: Start coordinates, shape ``(3,)``.
        end: End coordinates, shape ``(3,)``.
        hosts: The host elements; empty outside every host.
    """

    index: int
    polyline: int
    label: str | None
    piece: int
    t: np.ndarray
    start: np.ndarray
    end: np.ndarray
    hosts: tuple[SegmentHost, ...]

    @property
    def length(self) -> float:
        """The segment length."""
        return float(np.linalg.norm(self.end - self.start))

    @property
    def shared(self) -> bool:
        """Whether the segment runs along a boundary shared by several hosts."""
        return len(self.hosts) > 1

    @property
    def outside(self) -> bool:
        """Whether the segment lies outside every host."""
        return not self.hosts


@dataclass(frozen=True, slots=True, eq=False)
class SegmentHostTable:
    """The (segment, host) pairs whose host has one element type, one row per pair.

    Args:
        type: The host element type.
        segment: Index of the segment of each pair, shape ``(n,)``.
        rows: Row of each host in ``mesh.blocks_by_type()[type]``, shape ``(n,)``.
        element_tags: Host element tags, shape ``(n,)``.
        connectivity: Host node rows, shape ``(n, k)``.
        xi: Parametric coordinates of the segment start and end in the host, shape
            ``(n, 2, dim)``.
        points: Segment start and end coordinates, shape ``(n, 2, 3)``.
        lengths: Segment lengths, shape ``(n,)``.
    """

    type: ElementType
    segment: np.ndarray
    rows: np.ndarray
    element_tags: np.ndarray
    connectivity: np.ndarray
    xi: np.ndarray
    points: np.ndarray
    lengths: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class Segments:
    """Polylines split into segments by host element.

    Index or iterate for `Segment` objects, call `by_type` for vectorized tables, or use
    the flat arrays below. Segment ``i`` has hosts ``host_offsets[i]:host_offsets[i + 1]``
    in the host arrays. A segment with no host lies outside every host element; one with
    several hosts runs along a boundary shared by those elements.

    Args:
        mesh: The mesh holding the host elements.
        labels: The label of each input polyline (``None`` for point arrays), shape ``(L,)``.
        polyline: Index of the input polyline of each segment, shape ``(S,)``.
        piece: Index of the straight piece within its polyline, shape ``(S,)``.
        t: Piece parameter of the segment start and end, in ``[0, 1]``, shape ``(S, 2)``.
        points: Start and end coordinates, shape ``(S, 2, 3)``.
        host_offsets: Offsets into the host arrays, shape ``(S + 1,)``.
        host_types: `ElementType` code of each host, shape ``(H,)``.
        host_rows: Row of each host in ``mesh.blocks_by_type()[type]``, shape ``(H,)``.
        host_xi: Parametric coordinates of the segment start and end in each host, padded
            with zeros to three components, shape ``(H, 2, 3)``.
    """

    mesh: Mesh
    labels: tuple[str | None, ...]
    polyline: np.ndarray
    piece: np.ndarray
    t: np.ndarray
    points: np.ndarray
    host_offsets: np.ndarray
    host_types: np.ndarray
    host_rows: np.ndarray
    host_xi: np.ndarray

    def __len__(self) -> int:
        """The number of segments."""
        return len(self.polyline)

    def __getitem__(self, index: int) -> Segment:
        """Return segment ``index`` as a `Segment`.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        i = _check_index(index, len(self))
        hosts = tuple(
            SegmentHost(
                type=element_type,
                row=row,
                tag=tag,
                connectivity=connectivity,
                xi_start=xi[0],
                xi_end=xi[1],
            )
            for element_type, row, tag, connectivity, xi in _hosts(
                self.mesh, self.host_types, self.host_rows, self.host_xi, self.host_offsets, i
            )
        )
        polyline = int(self.polyline[i])
        return Segment(
            index=i,
            polyline=polyline,
            label=self.labels[polyline],
            piece=int(self.piece[i]),
            t=self.t[i],
            start=self.points[i, 0],
            end=self.points[i, 1],
            hosts=hosts,
        )

    def __iter__(self) -> Iterator[Segment]:
        """Iterate over the segments in order."""
        return (self[i] for i in range(len(self)))

    def of_polyline(self, polyline: int | str) -> tuple[Segment, ...]:
        """Return the segments of one input polyline, in order along it.

        Args:
            polyline: The polyline's index in the input, or the label of its shape.

        Returns:
            The polyline's segments.

        Raises:
            KeyError: If no input polyline has the label, or several do.
            IndexError: If the index is out of range.
        """
        if isinstance(polyline, str):
            matches = [k for k, label in enumerate(self.labels) if label == polyline]
            if len(matches) != 1:
                found = "no" if not matches else f"{len(matches)}"
                msg = f"{found} input polylines are labelled {polyline!r}"
                raise KeyError(msg)
            index = matches[0]
        else:
            index = _check_index(polyline, len(self.labels))
        return tuple(self[int(i)] for i in np.flatnonzero(self.polyline == index))

    def by_type(self) -> Mapping[ElementType, SegmentHostTable]:
        """Return the (segment, host) pairs grouped by host element type.

        Returns:
            A read-only mapping with one `SegmentHostTable` per host element type present.
        """
        segment = np.repeat(np.arange(len(self), dtype=np.int64), self.host_counts)
        lengths = self.lengths
        tables: dict[ElementType, SegmentHostTable] = {}
        for element_type, pick, rows, tags, connectivity, dim in _by_type(
            self.mesh, self.host_types, self.host_rows
        ):
            seg = segment[pick]
            tables[element_type] = SegmentHostTable(
                type=element_type,
                segment=_frozen(seg),
                rows=_frozen(rows),
                element_tags=_frozen(tags),
                connectivity=_frozen(connectivity),
                xi=_frozen(self.host_xi[pick, :, :dim].copy()),
                points=_frozen(self.points[seg].copy()),
                lengths=_frozen(lengths[seg]),
            )
        return MappingProxyType(tables)

    @property
    def host_counts(self) -> np.ndarray:
        """Number of hosts of each segment, shape ``(S,)``."""
        return np.diff(self.host_offsets)

    @property
    def shared(self) -> np.ndarray:
        """True where a segment runs along a boundary shared by several hosts."""
        return self.host_counts > 1

    @property
    def outside(self) -> np.ndarray:
        """True where a segment lies outside every host."""
        return self.host_counts == 0

    @property
    def lengths(self) -> np.ndarray:
        """Segment lengths, shape ``(S,)``."""
        return np.linalg.norm(self.points[:, 1] - self.points[:, 0], axis=1)


@dataclass(frozen=True, slots=True, eq=False)
class PointHost:
    """One host element of a point.

    Args:
        type: The host element type.
        row: Row of the host in ``mesh.blocks_by_type()[type]``.
        tag: The host element tag.
        connectivity: The host's zero-based node rows, shape ``(k,)``.
        xi: Parametric coordinates of the point in the host, shape ``(dim,)``.
    """

    type: ElementType
    row: int
    tag: int
    connectivity: np.ndarray
    xi: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class PointHostTable:
    """The (point, host) pairs whose host has one element type, one row per pair.

    Args:
        type: The host element type.
        point: Index of the point of each pair, shape ``(n,)``.
        rows: Row of each host in ``mesh.blocks_by_type()[type]``, shape ``(n,)``.
        element_tags: Host element tags, shape ``(n,)``.
        connectivity: Host node rows, shape ``(n, k)``.
        xi: Parametric coordinates of the point in the host, shape ``(n, dim)``.
    """

    type: ElementType
    point: np.ndarray
    rows: np.ndarray
    element_tags: np.ndarray
    connectivity: np.ndarray
    xi: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class PointHosts:
    """Host elements of each point.

    ``located[i]`` gives the `PointHost` records of point ``i``; `by_type` gives vectorized
    tables. In the flat arrays, point ``i`` has hosts
    ``host_offsets[i]:host_offsets[i + 1]``; none if it lies outside every host, several if
    it lies on a shared boundary.

    Args:
        mesh: The mesh holding the host elements.
        host_offsets: Offsets into the host arrays, shape ``(P + 1,)``.
        host_types: `ElementType` code of each host, shape ``(H,)``.
        host_rows: Row of each host in ``mesh.blocks_by_type()[type]``, shape ``(H,)``.
        host_xi: Parametric coordinates of the point in each host, padded with zeros to
            three components, shape ``(H, 3)``.
    """

    mesh: Mesh
    host_offsets: np.ndarray
    host_types: np.ndarray
    host_rows: np.ndarray
    host_xi: np.ndarray

    def __len__(self) -> int:
        """The number of points."""
        return len(self.host_offsets) - 1

    def __getitem__(self, index: int) -> tuple[PointHost, ...]:
        """Return the hosts of point ``index``; empty outside every host.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        i = _check_index(index, len(self))
        return tuple(
            PointHost(type=element_type, row=row, tag=tag, connectivity=connectivity, xi=xi)
            for element_type, row, tag, connectivity, xi in _hosts(
                self.mesh, self.host_types, self.host_rows, self.host_xi, self.host_offsets, i
            )
        )

    def __iter__(self) -> Iterator[tuple[PointHost, ...]]:
        """Iterate over the hosts of each point in order."""
        return (self[i] for i in range(len(self)))

    def by_type(self) -> Mapping[ElementType, PointHostTable]:
        """Return the (point, host) pairs grouped by host element type.

        Returns:
            A read-only mapping with one `PointHostTable` per host element type present.
        """
        point = np.repeat(np.arange(len(self), dtype=np.int64), self.host_counts)
        tables: dict[ElementType, PointHostTable] = {}
        for element_type, pick, rows, tags, connectivity, dim in _by_type(
            self.mesh, self.host_types, self.host_rows
        ):
            tables[element_type] = PointHostTable(
                type=element_type,
                point=_frozen(point[pick]),
                rows=_frozen(rows),
                element_tags=_frozen(tags),
                connectivity=_frozen(connectivity),
                xi=_frozen(self.host_xi[pick, :dim].copy()),
            )
        return MappingProxyType(tables)

    @property
    def host_counts(self) -> np.ndarray:
        """Number of hosts of each point, shape ``(P,)``."""
        return np.diff(self.host_offsets)


def _check_index(index: int, n: int) -> int:
    i = int(index)
    if not -n <= i < n:
        msg = f"index {index} out of range for {n} items"
        raise IndexError(msg)
    return i % n


def _hosts(
    mesh: Mesh,
    types: np.ndarray,
    rows: np.ndarray,
    xi: np.ndarray,
    offsets: np.ndarray,
    i: int,
) -> Iterator[tuple[ElementType, int, int, np.ndarray, np.ndarray]]:
    """Type, row, tag, node rows and trimmed ``xi`` of the hosts of item ``i``."""
    views = mesh.blocks_by_type()
    for h in range(int(offsets[i]), int(offsets[i + 1])):
        element_type = ElementType(int(types[h]))
        view = views[element_type]
        row = int(rows[h])
        dim = _DIM[_FAMILY[element_type]]
        tag = int(view.element_tags[row])
        yield element_type, row, tag, view.connectivity[row], xi[h, ..., :dim]


def _by_type(
    mesh: Mesh, types: np.ndarray, rows: np.ndarray
) -> Iterator[tuple[ElementType, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Per host type: host positions, rows, tags, node rows and parametric dimension."""
    views = mesh.blocks_by_type()
    for code in np.unique(types):
        element_type = ElementType(int(code))
        view = views[element_type]
        pick = np.flatnonzero(types == code)
        r = rows[pick]
        yield (
            element_type,
            pick,
            r,
            view.element_tags[r],
            view.connectivity[r],
            _DIM[_FAMILY[element_type]],
        )


def locate_points(
    mesh: Mesh,
    points: ArrayLike,
    hosts: Hosts | None = None,
    *,
    tol: float = 1e-9,
) -> PointHosts:
    """Find the host elements containing each point.

    Args:
        mesh: The mesh holding the host elements.
        points: Point coordinates, shape ``(P, 3)`` (or ``(P, 2)`` with ``z = 0``).
        hosts: The host elements: a physical group name or a sequence of names (the
            group's highest dimension), or rows per element type as from
            `Mesh.element_indices_in_group` (``None`` rows mean all elements of that type).
            Defaults to every supported element of the highest dimension in the mesh.
        tol: Relative tolerance; lengths scale with the typical host element size.

    Returns:
        The hosts of each point and the point's parametric coordinates in each.

    Raises:
        KeyError: If a host group name is not in the mesh.
        ValueError: If ``points`` has the wrong shape or a host type is not supported.

    Examples:
        >>> located = locate_points(mesh, [(1.0, 0.5)], hosts="beam")
        >>> [host.tag for host in located[0]]
    """
    pts = _as_points(points)
    grid = _HostGrid(mesh, hosts, tol)
    keys = grid.cell_keys(np.floor((pts - grid.origin) / grid.cell).astype(np.int64))
    point, elem = grid.candidates(keys)
    sub_owner, sub_first, sub_count = grid.sub_owner, grid.sub_first, grid.sub_count
    sub = np.repeat(sub_first[elem], sub_count[elem])
    sub += _ranges(sub_count[elem])
    rep = np.repeat(np.arange(len(elem)), sub_count[elem])
    g = np.einsum("skj,sj->sk", grid.a[sub], pts[point[rep]]) + grid.b[sub]
    inside = (g >= -grid.c[sub]).all(axis=1)
    hit_point = point[rep[inside]]
    hit_elem = sub_owner[sub[inside]]
    order = np.lexsort((hit_elem, hit_point))
    pairs = np.unique(np.stack([hit_point[order], hit_elem[order]], axis=1), axis=0)
    hit_point, hit_elem = pairs[:, 0], pairs[:, 1]
    xi = grid.parametric(hit_elem, pts[hit_point])
    offsets = np.zeros(len(pts) + 1, dtype=np.int64)
    np.add.at(offsets, hit_point + 1, 1)
    return PointHosts(
        mesh=mesh,
        host_offsets=_frozen(np.cumsum(offsets)),
        host_types=_frozen(grid.elem_type[hit_elem]),
        host_rows=_frozen(grid.elem_row[hit_elem]),
        host_xi=_frozen(xi),
    )


def segment_polylines(
    mesh: Mesh,
    polylines: Sequence[PolylineLike],
    hosts: Hosts | None = None,
    *,
    tol: float = 1e-9,
) -> Segments:
    """Split polylines into segments that each lie in one host element.

    A segment that runs along a boundary shared by several host elements lists all of
    them; a part outside every host becomes a segment with no host. Segments of zero
    length (a polyline crossing an element edge or vertex) are not produced.

    Args:
        mesh: The mesh holding the host elements.
        polylines: `Line` and `Polyline` shapes (their labels are kept), or point arrays of
            shape ``(n, 3)`` (or ``(n, 2)``) with ``n >= 2``. The shapes are not meshed:
            passing one to `build` as well makes it part of the mesh.
        hosts: The host elements: a physical group name or a sequence of names (the
            group's highest dimension), or rows per element type as from
            `Mesh.element_indices_in_group` (``None`` rows mean all elements of that type).
            Defaults to every supported element of the highest dimension in the mesh.
        tol: Relative tolerance; lengths scale with the typical host element size.

    Returns:
        The segments, in polyline and piece order and ordered along each piece.

    Raises:
        KeyError: If a host group name is not in the mesh.
        TypeError: If a polyline is a shape other than `Line` or `Polyline`.
        ValueError: If a polyline has fewer than two points, or a host type is not
            supported.

    Examples:
        >>> bar = Polyline([(0.2, 0.1), (2.0, 0.1), (2.0, 0.9)], label="bar")
        >>> segments = segment_polylines(mesh, [bar], hosts="beam")
        >>> [len(s.hosts) for s in segments.of_polyline("bar")]
    """
    grid = _HostGrid(mesh, hosts, tol)
    labels = tuple(line.label if isinstance(line, (Line, Polyline)) else None for line in polylines)
    p0, p1, owner, piece_no = _pieces(polylines)
    n_pieces = len(p0)
    d = p1 - p0
    length = np.linalg.norm(d, axis=1)
    # Elements are enlarged by ``tol``; breakpoints closer than ten times that are merged.
    t_tol = np.where(length > 0, 10.0 * grid.length_tol / np.maximum(length, 1e-300), 1.0)
    cells, cell_piece = _crossed_cells(p0, d, grid)
    keys = grid.cell_keys(cells)
    # The previous cell along the same piece; an element is tested only in the first of its
    # cells that the piece visits (the visited cells inside an element's box are contiguous).
    has_prev = np.zeros(len(cells), dtype=bool)
    has_prev[1:] = cell_piece[1:] == cell_piece[:-1]
    prev = np.roll(cells, 1, axis=0)
    pairs: list[np.ndarray] = []
    lo_all: list[np.ndarray] = []
    hi_all: list[np.ndarray] = []
    batch = max(1, _PAIR_BATCH // 64)
    for start in range(0, len(cells), batch):
        query, elem = grid.candidates(keys[start : start + batch])
        query += start
        seen = has_prev[query] & (
            (prev[query] >= grid.cell_lo[elem]) & (prev[query] <= grid.cell_hi[elem])
        ).all(axis=1)
        query, elem = query[~seen], elem[~seen]
        piece = cell_piece[query]
        near = _line_hits_box(p0[piece], d[piece], grid.box_lo[elem], grid.box_hi[elem])
        piece, elem = piece[near], elem[near]
        lo, hi = grid.clip(elem, p0[piece], d[piece])
        hit = hi - lo > t_tol[piece]
        pairs.append(np.stack([piece[hit], elem[hit]], axis=1))
        lo_all.append(lo[hit])
        hi_all.append(hi[hit])
    hits = np.concatenate([np.empty((0, 2), dtype=np.int64), *pairs])
    lo = np.concatenate([np.empty(0), *lo_all])
    hi = np.concatenate([np.empty(0), *hi_all])
    return _assemble(grid, hits, lo, hi, p0, d, owner, piece_no, t_tol, n_pieces, labels)


def _assemble(
    grid: _HostGrid,
    hits: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    p0: np.ndarray,
    d: np.ndarray,
    owner: np.ndarray,
    piece_no: np.ndarray,
    t_tol: np.ndarray,
    n_pieces: int,
    labels: tuple[str | None, ...],
) -> Segments:
    hit_piece, hit_elem = hits[:, 0], hits[:, 1]
    # Breakpoints: piece ends and every interval end, merged within the tolerance.
    bp_piece = np.concatenate([np.arange(n_pieces), np.arange(n_pieces), hit_piece, hit_piece])
    bp_t = np.concatenate([np.zeros(n_pieces), np.ones(n_pieces), lo, hi])
    order = np.lexsort((bp_t, bp_piece))
    bp_piece, bp_t = bp_piece[order], bp_t[order]
    head = np.ones(1, dtype=bool)
    new_piece = np.concatenate([head, bp_piece[1:] != bp_piece[:-1]])
    gap = np.concatenate([head, np.diff(bp_t) > t_tol[bp_piece[1:]]])
    keep = new_piece | gap
    # A merged run keeps its last value only at the piece end (t = 1).
    bp_piece, bp_t = bp_piece[keep], bp_t[keep]
    last = np.concatenate([bp_piece[1:] != bp_piece[:-1], np.ones(1, dtype=bool)])
    bp_t[last] = 1.0
    seg = ~last
    seg_piece = bp_piece[seg]
    t0 = bp_t[seg]
    t1 = bp_t[np.flatnonzero(seg) + 1]
    # Hosts: an interval covers the segments whose midpoint lies inside it.
    mid_key = 2.0 * seg_piece + 0.5 * (t0 + t1)
    first = np.searchsorted(mid_key, 2.0 * hit_piece + lo, side="left")
    stop = np.searchsorted(mid_key, 2.0 * hit_piece + hi, side="right")
    count = np.maximum(stop - first, 0)
    host_seg = np.repeat(first, count) + _ranges(count)
    host_elem = np.repeat(hit_elem, count)
    order = np.lexsort((host_elem, host_seg))
    host_seg, host_elem = host_seg[order], host_elem[order]
    offsets = np.zeros(len(t0) + 1, dtype=np.int64)
    np.add.at(offsets, host_seg + 1, 1)
    start = p0[seg_piece] + t0[:, None] * d[seg_piece]
    end = p0[seg_piece] + t1[:, None] * d[seg_piece]
    xi = np.stack(
        [
            grid.parametric(host_elem, start[host_seg]),
            grid.parametric(host_elem, end[host_seg]),
        ],
        axis=1,
    )
    return Segments(
        mesh=grid.mesh,
        labels=labels,
        polyline=_frozen(owner[seg_piece]),
        piece=_frozen(piece_no[seg_piece]),
        t=_frozen(np.stack([t0, t1], axis=1)),
        points=_frozen(np.stack([start, end], axis=1)),
        host_offsets=_frozen(np.cumsum(offsets)),
        host_types=_frozen(grid.elem_type[host_elem]),
        host_rows=_frozen(grid.elem_row[host_elem]),
        host_xi=_frozen(xi.reshape(-1, 2, 3)),
    )


class _HostGrid:
    """Host elements as affine sub-simplex constraints, binned in a uniform cell grid."""

    def __init__(self, mesh: Mesh, hosts: Hosts | None, tol: float) -> None:
        self.mesh = mesh
        views = mesh.blocks_by_type()
        coords = np.asarray(mesh.nodes.coords, dtype=float)
        if isinstance(hosts, str):
            hosts = _group_hosts(mesh, [hosts])
        elif isinstance(hosts, Sequence):
            hosts = _group_hosts(mesh, list(hosts))
        if hosts is None:
            present = [t for t in views if t in _FAMILY and len(views[t].element_tags)]
            top = max((_DIM[_FAMILY[t]] for t in present), default=0)
            hosts = {t: None for t in present if _DIM[_FAMILY[t]] == top}
        types: list[np.ndarray] = []
        rows: list[np.ndarray] = []
        blocks: list[tuple[str, np.ndarray]] = []
        lows: list[np.ndarray] = []
        highs: list[np.ndarray] = []
        for element_type, selected in hosts.items():
            family = _FAMILY.get(element_type)
            if family is None:
                msg = f"unsupported host element type {element_type.name}"
                raise ValueError(msg)
            view = views.get(element_type)
            n = 0 if view is None else len(view.element_tags)
            r = np.arange(n, dtype=np.int64) if selected is None else np.asarray(selected, np.int64)
            if view is None or not len(r):
                continue
            conn = view.connectivity[r]
            xyz = coords[conn]
            types.append(np.full(len(r), int(element_type), dtype=np.int64))
            rows.append(r)
            blocks.append((family, xyz[:, : _CORNERS[family]]))
            lows.append(xyz.min(axis=1))
            highs.append(xyz.max(axis=1))
        self.elem_type = np.concatenate([np.empty(0, np.int64), *types])
        self.elem_row = np.concatenate([np.empty(0, np.int64), *rows])
        self.n_elem = max(len(self.elem_type), 1)
        lo = np.concatenate([np.empty((0, 3)), *lows])
        hi = np.concatenate([np.empty((0, 3)), *highs])
        size = float(np.median((hi - lo).max(axis=1))) if len(lo) else 1.0
        size = size if size > 0 else 1.0
        self.length_tol = tol * size
        self.cell = _CELL_FACTOR * size
        self.box_lo = lo - self.length_tol
        self.box_hi = hi + self.length_tol
        self.origin = (lo.min(axis=0) if len(lo) else np.zeros(3)) - size
        self._build_constraints(blocks, tol)
        self._bin(lo - self.length_tol, hi + self.length_tol)

    # -- constraints ---------------------------------------------------------

    def _build_constraints(self, blocks: list[tuple[str, np.ndarray]], tol: float) -> None:
        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        owner_parts: list[np.ndarray] = []
        count = np.zeros(len(self.elem_type), dtype=np.int64)
        offset = 0
        by_family: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for family, xyz in blocks:
            elems = np.arange(offset, offset + len(xyz))
            members, coords = by_family.setdefault(family, ([], []))
            members.append(elems)
            coords.append(xyz)
            for local in _SPLIT[family]:
                a, b, c = _simplex_constraints(xyz[:, list(local)], tol, self.length_tol)
                a_parts.append(a)
                b_parts.append(b)
                c_parts.append(c)
                owner_parts.append(elems)
            count[elems] = len(_SPLIT[family])
            offset += len(xyz)
        self._xyz = {f: (np.concatenate(m), np.concatenate(c)) for f, (m, c) in by_family.items()}
        owner = np.concatenate([np.empty(0, np.int64), *owner_parts])
        order = np.argsort(owner, kind="stable")
        self.sub_owner = owner[order]
        self.a = np.concatenate([np.empty((0, _K, 3)), *a_parts])[order]
        self.b = np.concatenate([np.empty((0, _K)), *b_parts])[order]
        self.c = np.concatenate([np.empty((0, _K)), *c_parts])[order]
        self.sub_count = count
        self.sub_first = np.cumsum(count) - count

    def clip(
        self, elem: np.ndarray, p0: np.ndarray, d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interval ``[lo, hi]`` of ``p0 + t d`` inside each element, ``t`` in ``[0, 1]``.

        Crossings use the exact element boundaries, so neighbouring elements meet at the
        same parameter. The tolerance only decides lines parallel to a boundary: a line
        running along a shared face or edge lies in every element sharing it.
        """
        counts = self.sub_count[elem]
        rep = np.repeat(np.arange(len(elem)), counts)
        sub = np.repeat(self.sub_first[elem], counts) + _ranges(counts)
        a = self.a[sub]
        tol = self.c[sub]
        g0 = np.einsum("skj,sj->sk", a, p0[rep]) + self.b[sub]
        slope = np.einsum("skj,sj->sk", a, d[rep])
        with np.errstate(divide="ignore", invalid="ignore"):
            root = -g0 / slope
        rising = slope > tol
        falling = slope < -tol
        parallel = ~rising & ~falling
        flat_out = (parallel & (np.minimum(g0, g0 + slope) < -tol)).any(axis=1)
        lo = np.maximum(np.where(rising, root, -np.inf).max(axis=1), 0.0)
        hi = np.minimum(np.where(falling, root, np.inf).min(axis=1), 1.0)
        hi = np.where(flat_out, -np.inf, hi)
        # An element is the union of its sub-simplices: one interval for a convex element.
        n = len(elem)
        elem_lo = np.full(n, np.inf)
        elem_hi = np.full(n, -np.inf)
        valid = hi > lo
        np.minimum.at(elem_lo, rep[valid], lo[valid])
        np.maximum.at(elem_hi, rep[valid], hi[valid])
        return elem_lo, elem_hi

    def parametric(self, elem: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Parametric coordinates ``(n, 3)`` of points ``x`` in elements ``elem``."""
        out = np.zeros((len(elem), 3))
        for family, (members, xyz) in self._xyz.items():
            local = np.searchsorted(members, elem)
            local = np.minimum(local, len(members) - 1)
            mask = members[local] == elem
            if not mask.any():
                continue
            c = xyz[local[mask]]
            out[mask] = _inverse_map(family, c, x[mask])
        return out

    # -- grid ------------------------------------------------------------------

    def _bin(self, lo: np.ndarray, hi: np.ndarray) -> None:
        clo = np.floor((lo - self.origin) / self.cell).astype(np.int64)
        chi = np.floor((hi - self.origin) / self.cell).astype(np.int64)
        self.cell_lo, self.cell_hi = clo, chi
        self.shape = (chi.max(axis=0) + 2) if len(chi) else np.ones(3, np.int64)
        span = chi - clo + 1
        counts = span.prod(axis=1)
        elem = np.repeat(np.arange(len(clo)), counts)
        k = _ranges(counts)
        sx, sy = span[elem, 0], span[elem, 1]
        cell = clo[elem] + np.stack([k % sx, (k // sx) % sy, k // (sx * sy)], axis=1)
        keys = self.cell_keys(cell)
        order = np.argsort(keys)
        self._keys = keys[order]
        self._elem = elem[order]

    def cell_keys(self, cell: np.ndarray) -> np.ndarray:
        """Integer key of each cell; cells outside the grid get key -1."""
        nx, ny, nz = (int(v) for v in self.shape)
        inside = ((cell >= 0) & (cell < np.array([nx, ny, nz]))).all(axis=1)
        keys = (cell[:, 0] * ny + cell[:, 1]) * nz + cell[:, 2]
        return np.where(inside, keys, -1)

    def candidates(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(query, element)`` pairs for every element binned in each query cell."""
        first = np.searchsorted(self._keys, keys, side="left")
        stop = np.searchsorted(self._keys, keys, side="right")
        count = np.where(keys >= 0, stop - first, 0)
        item = np.repeat(np.arange(len(keys)), count)
        elem = self._elem[np.repeat(first, count) + _ranges(count)]
        return item, elem


def _simplex_constraints(
    v: np.ndarray, tol: float, length_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Affine constraints ``a @ x + b >= -c`` describing each simplex.

    Tetrahedra give their four barycentric coordinates. Triangles give three barycentric
    coordinates and two bounds on the signed distance from their plane. ``c`` is the
    tolerance of each constraint. Degenerate simplices get an always-false constraint.
    """
    n = len(v)
    a = np.zeros((n, _K, 3))
    b = np.zeros((n, _K))
    c = np.zeros((n, _K))
    e = v[:, 1:] - v[:, :1]  # (n, k-1, 3)
    if v.shape[1] == 4:
        m = np.transpose(e, (0, 2, 1))  # columns are edges
    else:
        normal = np.cross(e[:, 0], e[:, 1])
        norm = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = normal / np.where(norm > 0, norm, 1.0)
        m = np.stack([e[:, 0], e[:, 1], normal], axis=2)
    det = np.linalg.det(m)
    scale = np.abs(e).max(axis=(1, 2)) ** 3
    good = np.abs(det) > 1e-12 * np.maximum(scale, 1e-300)
    inv = np.zeros_like(m)
    inv[good] = np.linalg.inv(m[good])
    # lambda_i = inv[i] @ (x - v0) for i = 1..3; lambda_0 = 1 - sum.
    origin = np.einsum("nij,nj->ni", inv, v[:, 0])
    if v.shape[1] == 4:
        a[:, 1:4] = inv
        b[:, 1:4] = -origin
        a[:, 0] = -inv.sum(axis=1)
        b[:, 0] = 1.0 + origin.sum(axis=1)
        c[:, :4] = tol
        b[:, 4] = 1.0
    else:
        a[:, 1:3] = inv[:, :2]
        b[:, 1:3] = -origin[:, :2]
        a[:, 0] = -inv[:, :2].sum(axis=1)
        b[:, 0] = 1.0 + origin[:, :2].sum(axis=1)
        c[:, :3] = tol
        a[:, 3] = inv[:, 2]
        b[:, 3] = -origin[:, 2]
        a[:, 4] = -inv[:, 2]
        b[:, 4] = origin[:, 2]
        c[:, 3:] = length_tol
    a[~good] = 0.0
    b[~good] = -1.0
    c[~good] = 0.0
    return a, b, c


def _inverse_map(family: str, c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Parametric coordinates of ``x`` in elements with corner coordinates ``c``."""
    out = np.zeros((len(x), 3))
    if family in {"tri", "tet"}:
        e = c[:, 1:] - c[:, :1]  # (n, d, 3)
        rhs = x - c[:, 0]
        # Least squares e^T xi = rhs, exact for points in the element (plane).
        m = np.einsum("nik,njk->nij", e, e)
        r = np.einsum("nik,nk->ni", e, rhs)
        out[:, : e.shape[1]] = np.linalg.solve(m, r[..., None])[..., 0]
        return out
    ref = _QUAD_REF if family == "quad" else _HEX_REF
    dim = ref.shape[1]
    xi = np.zeros((len(x), dim))
    for _ in range(_NEWTON_STEPS):
        n, dn = _bilinear(ref, xi)  # (n, k), (n, k, dim)
        res = np.einsum("nk,nkj->nj", n, c) - x
        jac = np.einsum("nkd,nkj->njd", dn, c)  # (n, 3, dim)
        jtj = np.einsum("njd,nje->nde", jac, jac)
        jtr = np.einsum("njd,nj->nd", jac, res)
        xi = xi - np.linalg.solve(jtj, jtr[..., None])[..., 0]
    out[:, :dim] = xi
    return out


def _bilinear(ref: np.ndarray, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Multilinear shape functions on ``[-1, 1]^d`` and their derivatives."""
    terms = 1.0 + ref[None, :, :] * xi[:, None, :]  # (n, k, d)
    n = terms.prod(axis=2) / 2.0 ** ref.shape[1]
    dn = np.empty(terms.shape)
    for j in range(ref.shape[1]):
        others = np.delete(terms, j, axis=2).prod(axis=2)
        dn[:, :, j] = ref[None, :, j] * others / 2.0 ** ref.shape[1]
    return n, dn


def _crossed_cells(p0: np.ndarray, d: np.ndarray, grid: _HostGrid) -> tuple[np.ndarray, np.ndarray]:
    """Grid cells each piece passes through, in order along the piece, and their piece."""
    rel = (p0 - grid.origin) / grid.cell
    dr = d / grid.cell
    start = np.floor(np.minimum(rel, rel + dr)).astype(np.int64)
    end = np.floor(np.maximum(rel, rel + dr)).astype(np.int64)
    params: list[np.ndarray] = [np.zeros(len(p0)), np.ones(len(p0))]
    pieces: list[np.ndarray] = [np.arange(len(p0)), np.arange(len(p0))]
    for axis in range(3):
        n_planes = end[:, axis] - start[:, axis]
        piece = np.repeat(np.arange(len(p0)), n_planes)
        plane = np.repeat(start[:, axis] + 1, n_planes) + _ranges(n_planes)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (plane - rel[piece, axis]) / dr[piece, axis]
        params.append(np.clip(t, 0.0, 1.0))
        pieces.append(piece)
    t = np.concatenate(params)
    piece = np.concatenate(pieces)
    order = np.lexsort((t, piece))
    t, piece = t[order], piece[order]
    same = piece[1:] == piece[:-1]
    mid = 0.5 * (t[1:] + t[:-1])[same]
    mp = piece[1:][same]
    cell = np.floor(rel[mp] + mid[:, None] * dr[mp]).astype(np.int64)
    repeat = np.zeros(len(cell), dtype=bool)
    repeat[1:] = (mp[1:] == mp[:-1]) & (cell[1:] == cell[:-1]).all(axis=1)
    return cell[~repeat], mp[~repeat]


def _line_hits_box(p0: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """True where ``p0 + t d``, ``t`` in ``[0, 1]``, meets the box ``[lo, hi]`` (slab test)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (lo - p0) * inv
        t2 = (hi - p0) * inv
    parallel = d == 0.0
    inside = (p0 >= lo) & (p0 <= hi)
    t_near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    t_far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    enter = np.maximum(t_near.max(axis=1), 0.0)
    leave = np.minimum(t_far.min(axis=1), 1.0)
    return enter <= leave


def _group_hosts(mesh: Mesh, names: list[str]) -> dict[ElementType, np.ndarray]:
    """Rows per element type of the named groups, each at the group's highest dimension."""
    selected: dict[ElementType, list[np.ndarray]] = {}
    for name in names:
        groups = mesh.physical_groups_named(name)
        if not groups:
            msg = f"no physical group named {name!r}"
            raise KeyError(msg)
        dim = max(g.dim for g in groups)
        for element_type, rows in mesh.element_indices_in_group(name, dim).items():
            if element_type in _FAMILY:
                selected.setdefault(element_type, []).append(np.asarray(rows, np.int64))
    return {t: np.unique(np.concatenate(r)) for t, r in selected.items()}


def _polyline_points(line: PolylineLike, i: int) -> ArrayLike:
    if isinstance(line, Line):
        return [(p.x, p.y, p.z) for p in (line.start, line.end)]
    if isinstance(line, Polyline):
        return [(p.x, p.y, p.z) for p in line.points]
    if hasattr(line, "dimension") and hasattr(line, "label"):
        msg = (
            f"polyline {i} is a {type(line).__name__}; use a Line, a Polyline or a point "
            "array (discretise curves first)"
        )
        raise TypeError(msg)
    return line


def _pieces(
    polylines: Sequence[PolylineLike],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    numbers: list[np.ndarray] = []
    for i, line in enumerate(polylines):
        pts = _as_points(_polyline_points(line, i))
        if len(pts) < 2:
            msg = f"polyline {i} needs at least two points, got {len(pts)}"
            raise ValueError(msg)
        starts.append(pts[:-1])
        ends.append(pts[1:])
        owners.append(np.full(len(pts) - 1, i, dtype=np.int64))
        numbers.append(np.arange(len(pts) - 1, dtype=np.int64))
    empty3 = np.empty((0, 3))
    empty = np.empty(0, np.int64)
    return (
        np.concatenate([empty3, *starts]),
        np.concatenate([empty3, *ends]),
        np.concatenate([empty, *owners]),
        np.concatenate([empty, *numbers]),
    )


def _as_points(points: ArrayLike) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] not in {2, 3}:
        msg = f"points must have shape (n, 2) or (n, 3), got {pts.shape}"
        raise ValueError(msg)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])
    return pts


def _ranges(counts: np.ndarray) -> np.ndarray:
    """``concatenate([arange(c) for c in counts])`` without a loop."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    starts = np.cumsum(counts) - counts
    return np.arange(total, dtype=np.int64) - np.repeat(starts, counts)


def _frozen(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array
