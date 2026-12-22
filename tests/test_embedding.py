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

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from shapemesh import (
    Box,
    Circle,
    ElementBlock,
    ElementType,
    Line,
    Mesh,
    MeshMetadata,
    MeshSettings,
    NodeTable,
    Polyline,
    Rectangle,
    Vec3,
    build,
    locate_points,
    segment_polylines,
)
from shapemesh.embedding import Segments

ATOL = 1e-12
RTOL = 1e-12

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


@pytest.fixture(scope="module")
def plate() -> Mesh:
    """TRI6 mesh of a 2 x 1 rectangle."""
    return build(
        Rectangle(origin=Vec3(0, 0), dx=2.0, dy=1.0, label="r"), MeshSettings(0.2, order=2)
    )


@pytest.fixture(scope="module")
def cube() -> Mesh:
    """TET10 mesh of the unit cube."""
    return build(
        Box(origin=Vec3(0, 0, 0), dx=1.0, dy=1.0, dz=1.0, label="b"), MeshSettings(0.15, order=2)
    )


def _manual_mesh(element_type: ElementType, coords: np.ndarray, conn: np.ndarray, dim: int) -> Mesh:
    tags = np.arange(1, len(coords) + 1, dtype=np.int64)
    nodes = NodeTable(tags, coords)
    block = ElementBlock(
        dim, 1, element_type, np.arange(1, len(conn) + 1, dtype=np.int64), tags[conn]
    )
    return Mesh(nodes, (block,), (), (), MeshMetadata(dim=dim))


def _quad_grid(n: int, *, seed: int) -> Mesh:
    """QUAD4 grid on the unit square with randomly moved interior nodes."""
    g = np.linspace(0.0, 1.0, n + 1)
    x, y = np.meshgrid(g, g, indexing="ij")
    coords = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    interior = (coords[:, 0] > 0) & (coords[:, 0] < 1) & (coords[:, 1] > 0) & (coords[:, 1] < 1)
    rng = np.random.default_rng(seed)
    coords[interior, :2] += rng.uniform(-0.2, 0.2, (int(interior.sum()), 2)) / n
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    conn = np.stack(
        [idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()],
        axis=1,
    )
    return _manual_mesh(ElementType.QUAD4, coords, conn, 2)


def _hex_grid(n: int) -> Mesh:
    """HEX8 grid of a sheared, stretched unit cube (planar faces)."""
    g = np.linspace(0.0, 1.0, n + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    ref = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    shear = np.array([[1.0, 0.3, 0.1], [0.0, 1.5, 0.2], [0.0, 0.0, 0.8]])
    coords = ref @ shear.T
    idx = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    corners = [
        idx[:-1, :-1, :-1],
        idx[1:, :-1, :-1],
        idx[1:, 1:, :-1],
        idx[:-1, 1:, :-1],
        idx[:-1, :-1, 1:],
        idx[1:, :-1, 1:],
        idx[1:, 1:, 1:],
        idx[:-1, 1:, 1:],
    ]
    conn = np.stack([c.ravel() for c in corners], axis=1)
    return _manual_mesh(ElementType.HEX8, coords, conn, 3)


def _segment_of_host(segments: Segments) -> np.ndarray:
    return np.repeat(np.arange(len(segments.t)), segments.host_counts)


def _map(element_type: ElementType, corners: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Physical point of parametric ``xi`` from corner coordinates."""
    if element_type in {ElementType.TRI3, ElementType.TRI6}:
        e = corners[:, 1:3] - corners[:, :1]
        return corners[:, 0] + np.einsum("nj,njk->nk", xi[:, :2], e)
    if element_type in {ElementType.TET4, ElementType.TET10}:
        e = corners[:, 1:4] - corners[:, :1]
        return corners[:, 0] + np.einsum("nj,njk->nk", xi, e)
    ref = _QUAD_REF if element_type is ElementType.QUAD4 else _HEX_REF
    d = ref.shape[1]
    n = (1.0 + ref[None] * xi[:, None, :d]).prod(axis=2) / 2.0**d
    return np.einsum("nk,nkj->nj", n, corners)


def _check_back_map(mesh: Mesh, segments: Segments, n_corners: int) -> None:
    seg = _segment_of_host(segments)
    coords = mesh.nodes.coords
    for element_type in np.unique(segments.host_types):
        mine = segments.host_types == element_type
        conn = mesh.blocks_by_type()[ElementType(element_type)].connectivity
        corners = coords[conn[segments.host_rows[mine], :n_corners]]
        for end in (0, 1):
            x = _map(ElementType(element_type), corners, segments.host_xi[mine, end])
            assert_allclose(x, segments.points[seg[mine], end], atol=1e-9)


def _check_tiling(segments: Segments, polylines: list[np.ndarray]) -> None:
    """Segments cover every piece from t = 0 to 1 without gaps and in order."""
    total = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in polylines)
    assert_allclose(segments.lengths.sum(), total, rtol=RTOL)
    same = (segments.polyline[1:] == segments.polyline[:-1]) & (
        segments.piece[1:] == segments.piece[:-1]
    )
    assert_allclose(segments.t[1:, 0][same], segments.t[:-1, 1][same], atol=ATOL)
    assert (segments.t[:, 1] > segments.t[:, 0]).all()


# -- 2D ----------------------------------------------------------------------


def test_diagonal_bar_in_tri6_plate(plate: Mesh):
    bar = np.array([[0.1, 0.05], [1.0, 0.7], [1.9, 0.3]])
    segments = segment_polylines(plate, [bar])
    _check_tiling(segments, [np.column_stack([bar, np.zeros(3)])])
    assert (segments.host_counts == 1).all()
    assert_array_equal(segments.host_types, int(ElementType.TRI6))
    same_piece = segments.piece[1:] == segments.piece[:-1]
    assert (segments.host_rows[1:] != segments.host_rows[:-1])[same_piece].all()
    _check_back_map(plate, segments, 3)
    assert (segments.host_xi[..., :2] >= -1e-9).all()
    assert (segments.host_xi[..., :2].sum(axis=2) <= 1.0 + 1e-9).all()
    assert_allclose(segments.host_xi[..., 2], 0.0)


def test_bar_leaving_the_plate_gets_outside_segments(plate: Mesh):
    bar = np.array([[-0.5, 0.5], [2.5, 0.5]])
    segments = segment_polylines(plate, [bar])
    _check_tiling(segments, [np.column_stack([bar, np.zeros(2)])])
    outside = segments.outside
    assert outside[0] and outside[-1] and outside.sum() == 2
    assert_allclose(segments.lengths[outside], 0.5, rtol=RTOL)


def test_bar_along_an_interior_edge_is_shared(plate: Mesh):
    conn = plate.blocks_by_type()[ElementType.TRI6].connectivity[:, :3]
    edges = np.sort(conn[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    edge = unique[counts == 2][0]
    owners = np.flatnonzero(
        (np.sort(conn, axis=1)[:, :, None] == edge[None, None, :]).any(axis=1).all(axis=1)
    )
    bar = plate.nodes.coords[edge]
    segments = segment_polylines(plate, [bar])
    assert len(segments.t) == 1
    assert segments.shared[0]
    assert_array_equal(np.sort(segments.host_rows), np.sort(owners))
    _check_back_map(plate, segments, 3)


def test_bar_along_the_boundary_has_one_host(plate: Mesh):
    segments = segment_polylines(plate, [np.array([[0.3, 0.0], [1.7, 0.0]])])
    assert (segments.host_counts == 1).all()
    assert_allclose(segments.lengths.sum(), 1.4, rtol=RTOL)


def test_out_of_plane_bar_misses_a_plane_mesh(plate: Mesh):
    segments = segment_polylines(plate, [np.array([[1.0, 0.5, -1.0], [1.0, 0.5, 1.0]])])
    assert segments.outside.all()


def test_host_subset_leaves_the_rest_outside(plate: Mesh):
    view = plate.blocks_by_type()[ElementType.TRI6]
    centroid_x = plate.nodes.coords[view.connectivity[:, :3], 0].mean(axis=1)
    left = np.flatnonzero(centroid_x < 1.0)
    bar = np.array([[0.1, 0.5], [1.9, 0.5]])
    segments = segment_polylines(plate, [bar], {ElementType.TRI6: left})
    assert set(segments.host_rows.tolist()) <= set(left.tolist())
    assert segments.outside.any()
    _check_tiling(segments, [np.column_stack([bar, np.zeros(2)])])


def test_distorted_quads():
    mesh = _quad_grid(8, seed=3)
    rng = np.random.default_rng(4)
    bars = [np.column_stack([rng.uniform(0.02, 0.98, (4, 2)), np.zeros(4)]) for _ in range(20)]
    segments = segment_polylines(mesh, bars)
    _check_tiling(segments, bars)
    assert not segments.outside.any()
    _check_back_map(mesh, segments, 4)
    assert (np.abs(segments.host_xi[..., :2]) <= 1.0 + 1e-9).all()


# -- 3D ----------------------------------------------------------------------


def test_diagonal_bars_in_tet10_cube(cube: Mesh):
    rng = np.random.default_rng(7)
    bars = [rng.uniform(0.0, 1.0, (3, 3)) for _ in range(50)]
    segments = segment_polylines(cube, bars)
    _check_tiling(segments, bars)
    assert not segments.outside.any()
    assert (segments.host_counts == 1).all()
    _check_back_map(cube, segments, 4)
    xi = segments.host_xi
    assert (xi >= -1e-9).all()
    assert (xi.sum(axis=2) <= 1.0 + 1e-9).all()


def test_space_diagonal_through_the_cube(cube: Mesh):
    bar = np.array([[-0.1, -0.1, -0.1], [1.1, 1.1, 1.1]])
    segments = segment_polylines(cube, [bar])
    _check_tiling(segments, [bar])
    assert segments.outside[0] and segments.outside[-1]
    inside = segments.lengths[~segments.outside].sum()
    assert_allclose(inside, np.sqrt(3.0), rtol=1e-9)


def test_bar_along_a_tet_edge_lists_every_tet_around_it(cube: Mesh):
    conn = cube.blocks_by_type()[ElementType.TET10].connectivity[:, :4]
    pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    edges = np.sort(conn[:, pairs].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    edge = unique[np.argmax(counts)]
    around = np.flatnonzero(np.isin(conn, edge).sum(axis=1) == 2)
    segments = segment_polylines(cube, [cube.nodes.coords[edge]])
    assert len(segments.t) == 1
    assert_array_equal(np.sort(segments.host_rows), np.sort(around))
    _check_back_map(cube, segments, 4)


def test_sheared_hexes():
    mesh = _hex_grid(5)
    rng = np.random.default_rng(11)
    ref = rng.uniform(0.02, 0.98, (30, 2, 3))
    shear = np.array([[1.0, 0.3, 0.1], [0.0, 1.5, 0.2], [0.0, 0.0, 0.8]])
    bars = [r @ shear.T for r in ref]
    segments = segment_polylines(mesh, bars)
    _check_tiling(segments, bars)
    assert not segments.outside.any()
    _check_back_map(mesh, segments, 8)
    assert (np.abs(segments.host_xi) <= 1.0 + 1e-9).all()


def test_many_bars_and_pieces_keep_their_order(cube: Mesh):
    rng = np.random.default_rng(5)
    bars = [rng.uniform(0.0, 1.0, (rng.integers(2, 6), 3)) for _ in range(30)]
    segments = segment_polylines(cube, bars)
    key = segments.polyline * 1000 + segments.piece
    assert (np.diff(key) >= 0).all()
    for i, bar in enumerate(bars):
        assert set(segments.piece[segments.polyline == i].tolist()) == set(range(len(bar) - 1))


# -- points --------------------------------------------------------------------


def test_locate_points(cube: Mesh):
    rng = np.random.default_rng(2)
    points = np.vstack([rng.uniform(0.0, 1.0, (200, 3)), [[2.0, 0.5, 0.5]]])
    hosts = locate_points(cube, points)
    counts = hosts.host_counts
    assert (counts[:-1] == 1).all()
    assert counts[-1] == 0
    conn = cube.blocks_by_type()[ElementType.TET10].connectivity
    corners = cube.nodes.coords[conn[hosts.host_rows, :4]]
    x = _map(ElementType.TET4, corners, hosts.host_xi)
    assert_allclose(x, points[:-1], atol=1e-9)


def test_a_mesh_vertex_lies_in_every_element_around_it(plate: Mesh):
    conn = plate.blocks_by_type()[ElementType.TRI6].connectivity[:, :3]
    node, counts = np.unique(conn, return_counts=True)
    vertex = node[np.argmax(counts)]
    hosts = locate_points(plate, plate.nodes.coords[[vertex]])
    assert_array_equal(np.sort(hosts.host_rows), np.flatnonzero((conn == vertex).any(axis=1)))


# -- convenience views ---------------------------------------------------------


@pytest.fixture(scope="module")
def two_parts() -> Mesh:
    """TRI6 mesh of a 2 x 1 beam next to a 1 x 1 support, both labelled."""
    return build(
        [
            Rectangle(origin=Vec3(0, 0), dx=2.0, dy=1.0, label="beam"),
            Rectangle(origin=Vec3(2, 0), dx=1.0, dy=1.0, label="support"),
        ],
        MeshSettings(0.25, order=2),
    )


def test_hosts_by_group_name_match_the_row_mapping(two_parts: Mesh):
    bar = np.array([[0.1, 0.5], [2.9, 0.5]])
    by_name = segment_polylines(two_parts, [bar], hosts="beam")
    by_rows = segment_polylines(two_parts, [bar], two_parts.element_indices_in_group("beam", 2))
    assert_array_equal(by_name.host_rows, by_rows.host_rows)
    assert_allclose(by_name.t, by_rows.t, atol=ATOL)
    assert by_name.outside[-1]
    both = segment_polylines(two_parts, [bar], hosts=["beam", "support"])
    assert not both.outside.any()
    with pytest.raises(KeyError, match="no physical group"):
        segment_polylines(two_parts, [bar], hosts="slab")


def test_shapes_give_the_same_segments_as_point_arrays(two_parts: Mesh):
    points = [(0.1, 0.2), (1.0, 0.8), (2.5, 0.4)]
    shapes = [Line((0.1, 0.5), (2.9, 0.5)), Polyline(points, label="bent")]
    arrays = [np.array([(0.1, 0.5), (2.9, 0.5)]), np.array(points)]
    a = segment_polylines(two_parts, shapes)
    b = segment_polylines(two_parts, arrays)
    assert_allclose(a.points, b.points, atol=ATOL)
    assert_array_equal(a.host_rows, b.host_rows)
    assert a.labels == (None, "bent")
    assert b.labels == (None, None)
    with pytest.raises(TypeError, match="Circle"):
        segment_polylines(two_parts, [Circle((0.5, 0.5), 0.2)])


def test_segment_objects_follow_the_flat_arrays(two_parts: Mesh):
    segments = segment_polylines(two_parts, [Line((0.1, 0.5), (3.5, 0.5))], hosts="beam")
    views = two_parts.blocks_by_type()
    assert len(segments) == len(segments.t)
    for segment in segments:
        i = segment.index
        assert_allclose(segment.length, segments.lengths[i], rtol=RTOL)
        assert segment.outside == segments.outside[i]
        assert len(segment.hosts) == segments.host_counts[i]
        for k, host in enumerate(segment.hosts):
            h = segments.host_offsets[i] + k
            view = views[host.type]
            assert host.row == segments.host_rows[h]
            assert host.tag == view.element_tags[host.row]
            assert_array_equal(host.connectivity, view.connectivity[host.row])
            assert host.xi_start.shape == (2,)
            assert_allclose(host.xi_end, segments.host_xi[h, 1, :2], atol=ATOL)
    assert segments[-1].outside
    with pytest.raises(IndexError):
        segments[len(segments)]


def test_of_polyline_by_index_and_label(two_parts: Mesh):
    bars = [Line((0.1, 0.2), (1.9, 0.2), label="bottom"), Line((0.1, 0.8), (1.9, 0.8))]
    segments = segment_polylines(two_parts, bars)
    bottom = segments.of_polyline("bottom")
    assert [s.index for s in bottom] == list(np.flatnonzero(segments.polyline == 0))
    assert all(s.label == "bottom" for s in bottom)
    assert [s.index for s in segments.of_polyline(1)] == list(
        np.flatnonzero(segments.polyline == 1)
    )
    with pytest.raises(KeyError, match="labelled 'top'"):
        segments.of_polyline("top")


def test_by_type_tables_hold_every_host_pair(cube: Mesh):
    bars = [
        np.array([[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]]),
        np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 1.0]]),
    ]
    segments = segment_polylines(cube, bars)
    tables = segments.by_type()
    assert list(tables) == [ElementType.TET10]
    table = tables[ElementType.TET10]
    view = cube.blocks_by_type()[ElementType.TET10]
    assert_array_equal(table.segment, _segment_of_host(segments))
    assert_array_equal(table.element_tags, view.element_tags[segments.host_rows])
    assert table.connectivity.shape == (len(segments.host_rows), 10)
    assert table.xi.shape == (len(segments.host_rows), 2, 3)
    assert_allclose(table.points, segments.points[table.segment], atol=ATOL)
    assert_allclose(table.lengths, segments.lengths[table.segment], rtol=RTOL)
    with pytest.raises(ValueError, match="read-only"):
        table.rows[0] = 0


def test_point_hosts_objects_and_tables(plate: Mesh):
    located = locate_points(plate, [(0.5, 0.5), (5.0, 5.0)], hosts="r")
    assert len(located) == 2
    inside, outside = list(located)
    assert len(inside) == 1
    assert outside == ()
    assert inside[0].xi.shape == (2,)
    table = located.by_type()[ElementType.TRI6]
    assert_array_equal(table.point, [0])
    assert table.element_tags[0] == inside[0].tag
    assert_allclose(table.xi[0], inside[0].xi, atol=ATOL)


# -- errors --------------------------------------------------------------------


def test_errors(plate: Mesh):
    with pytest.raises(ValueError, match="at least two points"):
        segment_polylines(plate, [np.array([[0.0, 0.0]])])
    with pytest.raises(ValueError, match="shape"):
        locate_points(plate, np.zeros((3, 4)))
    with pytest.raises(ValueError, match="unsupported host element type"):
        segment_polylines(plate, [np.zeros((2, 3))], {ElementType.LINE3: None})
