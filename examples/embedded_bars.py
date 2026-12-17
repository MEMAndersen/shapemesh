# Copyright (C) 2026 Mads Kruse
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Embed reinforcement bars and monitoring points in a mesh they are not part of.

The bars are ordinary `Line` and `Polyline` shapes, but they are not passed to `build`, so
they are not meshed. `segment_polylines` splits each bar into segments that each lie in
one host element, and `locate_points` finds the elements holding single points. The
results can be read three ways: as objects (``segments[i]``), as tables per element type
(``segments.by_type()``), or as the flat arrays both are built from.
"""

import numpy as np

from shapemesh import (
    Box,
    ElementType,
    Line,
    MeshSettings,
    Polyline,
    Rectangle,
    build,
    locate_points,
    segment_polylines,
)

# A 4 x 1 concrete beam next to a support block. The line at y = 0.1 is meshed into the
# beam, so element edges run along it; a bar placed on it lies on shared edges.
beam = Rectangle(origin=(0, 0), dx=4, dy=1, label="beam")
support = Rectangle(origin=(4, 0), dx=1, dy=1, label="support")
cover_line = Line((0, 0.1), (4, 0.1))
mesh = build([beam, support, cover_line], MeshSettings(element_size=0.25, order=2))

# The bars: not part of the mesh. Labels name them in the results.
bars = [
    Line((0.05, 0.1), (3.95, 0.1), label="bottom"),  # on the meshed cover line
    Polyline([(0.2, 0.9), (2.0, 0.6), (3.8, 0.9)], label="bent"),  # two straight pieces
    Line((3.0, 0.5), (5.5, 0.5), label="long"),  # runs out of the beam
]

# Only the beam hosts the bars; the support is treated like empty space.
segments = segment_polylines(mesh, bars, hosts="beam")

print(f"{len(bars)} bars give {len(segments)} segments")
for bar in bars:
    mine = segments.of_polyline(str(bar.label))
    print(
        f"{bar.label}: {len(mine)} segments, length {sum(s.length for s in mine):.3f}, "
        f"{sum(s.shared for s in mine)} on shared edges, "
        f"{sum(s.outside for s in mine)} outside the beam"
    )

# Objects: one segment and its hosts. A segment on a shared edge has two hosts here (more
# around an edge in 3D); xi are the parametric coordinates of its ends in each host.
segment = segments.of_polyline("bottom")[0]
print(f"\nfirst segment of {segment.label!r}: {segment.start[:2]} to {segment.end[:2]}")
for host in segment.hosts:
    print(f"  element {host.tag} ({host.type.name}), nodes {host.connectivity}")
    print(f"    xi from {host.xi_start.round(3)} to {host.xi_end.round(3)}")

# Tables: every (segment, host) pair of one element type, for vectorized code. Check that
# the triangle corner map takes xi back to the segment ends:
# x = x0 + xi (x1 - x0) + eta (x2 - x0).
table = segments.by_type()[ElementType.TRI6]
corners = mesh.nodes.coords[table.connectivity[:, :3]]  # (n, 3, 3)
edges = corners[:, 1:] - corners[:, :1]
back = corners[:, None, 0] + np.einsum("ned,ndx->nex", table.xi, edges)
error = np.abs(back - table.points).max()
print(f"\n{len(table.segment)} (segment, host) pairs, largest map-back error {error:.1e}")

# Monitoring points: one inside an element, one on the beam vertex nearest (2, 0.5), which
# lies in every element around it, and one off the beam.
coords = mesh.nodes.coords
beam_nodes = np.unique(table.connectivity[:, :3])
vertex = beam_nodes[np.argmin(np.linalg.norm(coords[beam_nodes] - (2.0, 0.5, 0.0), axis=1))]
points = [(1.03, 0.47), tuple(coords[vertex, :2]), (6.0, 0.5)]
located = locate_points(mesh, points, hosts="beam")
for point, hosts in zip(points, located, strict=True):
    print(f"point {np.round(point, 3)} lies in beam elements {[h.tag for h in hosts]}")

# The same calls work in 3D.
block = build(Box(origin=(0, 0, 0), dx=1, dy=1, dz=1, label="block"), MeshSettings(0.25))
diagonal = segment_polylines(block, [Line((0.1, 0.2, 0.3), (0.9, 0.8, 0.7))])
print(
    f"\n3D: the diagonal bar splits into {len(diagonal)} segments, "
    f"length {diagonal.lengths.sum():.4f} (exact {np.linalg.norm((0.8, 0.6, 0.4)):.4f})"
)

# A bar along a mesh edge lists every tetrahedron around that edge as a host.
tets = block.blocks_by_type()[ElementType.TET4].connectivity
pairs = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
edge_nodes, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
a, b = block.nodes.coords[edge_nodes[np.argmax(counts)]]
along = segment_polylines(block, [Line(tuple(a), tuple(b))])
print(f"a bar along a mesh edge has {len(along[0].hosts)} hosts")
