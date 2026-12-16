# Copyright (C) 2026 Mads Kruse
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Embed reinforcement bars and monitoring points in a mesh they are not part of.

The bars are not meshed: `segment_polylines` splits each one into segments that lie in
one host element each, and `locate_points` finds the elements holding single points.
Every result gives host elements as rows of ``mesh.blocks_by_type()[type]`` and the
parametric coordinates of the segment ends (or point) in each host, ready for
evaluating the host's shape functions.
"""

import numpy as np

from shapemesh import (
    Box,
    ElementType,
    Line,
    MeshSettings,
    Rectangle,
    build,
    locate_points,
    segment_polylines,
)

# A 4 x 1 concrete beam next to a support block. The line at y = 0.1 is meshed into
# the beam, so element edges run along it; a bar placed on it lies on shared edges.
beam = Rectangle(origin=(0, 0), dx=4, dy=1, label="beam")
support = Rectangle(origin=(4, 0), dx=1, dy=1, label="support")
cover_line = Line((0, 0.1), (4, 0.1))
mesh = build([beam, support, cover_line], MeshSettings(element_size=0.25, order=2))

bars = [
    np.array([(0.05, 0.1), (3.95, 0.1)]),  # bottom bar, on the meshed cover line
    np.array([(0.2, 0.9), (2.0, 0.6), (3.8, 0.9)]),  # bent bar, two straight pieces
    np.array([(3.0, 0.5), (5.5, 0.5)]),  # runs out of the beam
]

# Only the beam hosts the bars: pass its element rows per type. Elements of the support
# are then treated like empty space.
hosts = mesh.element_indices_in_group("beam", dim=2)
segments = segment_polylines(mesh, bars, hosts=hosts)

print(f"{len(bars)} bars give {len(segments.t)} segments")
for i in range(len(bars)):
    mine = segments.polyline == i
    print(
        f"bar {i}: {mine.sum()} segments, length {segments.lengths[mine].sum():.3f}, "
        f"{segments.shared[mine].sum()} on shared edges, "
        f"{segments.outside[mine].sum()} outside the beam"
    )

# One segment in detail. Segment i has hosts host_offsets[i]:host_offsets[i + 1].
views = mesh.blocks_by_type()
i = int(np.flatnonzero(segments.shared)[0])
print(f"\nsegment {i} of bar {segments.polyline[i]}, piece {segments.piece[i]}")
print(f"  from {segments.points[i, 0, :2]} to {segments.points[i, 1, :2]}")
for h in range(segments.host_offsets[i], segments.host_offsets[i + 1]):
    view = views[ElementType(segments.host_types[h])]
    row = segments.host_rows[h]
    xi_start, xi_end = segments.host_xi[h, :, :2]
    print(f"  host element tag {view.element_tags[row]} ({view.type.name}),")
    print(f"    xi from {xi_start.round(3)} to {xi_end.round(3)}")

# Check: the corner map of each host takes xi back to the segment ends. For triangles
# x = x0 + xi (x1 - x0) + eta (x2 - x0).
coords = mesh.nodes.coords
tri6 = views[ElementType.TRI6]
inside = ~segments.outside
host_seg = np.repeat(np.arange(len(segments.t)), segments.host_counts)
corners = coords[tri6.connectivity[segments.host_rows, :3]]  # (H, 3, 3)
edges = corners[:, 1:] - corners[:, :1]
back = corners[:, None, 0] + np.einsum("hed,hdx->hex", segments.host_xi[:, :, :2], edges)
error = np.abs(back - segments.points[host_seg]).max()
print(f"\n{inside.sum()} hosted segments, largest map-back error {error:.1e}")

# Monitoring points: one inside an element, one on the beam vertex nearest (2, 0.5), which
# lies in every element around it, and one off the beam.
beam_nodes = np.unique(tri6.connectivity[hosts[ElementType.TRI6], :3])
vertex = beam_nodes[np.argmin(np.linalg.norm(coords[beam_nodes] - (2.0, 0.5, 0.0), axis=1))]
points = np.array([(1.03, 0.47, 0.0), coords[vertex], (6.0, 0.5, 0.0)])
located = locate_points(mesh, points, hosts=hosts)
for p, n in zip(points, located.host_counts, strict=True):
    print(f"point {p[:2]} lies in {n} beam element(s)")

# The same calls work in 3D.
block = build(Box(origin=(0, 0, 0), dx=1, dy=1, dz=1, label="block"), MeshSettings(0.25))
diagonal = segment_polylines(block, [np.array([(0.1, 0.2, 0.3), (0.9, 0.8, 0.7)])])
print(
    f"\n3D: the diagonal bar splits into {len(diagonal.t)} segments, "
    f"length {diagonal.lengths.sum():.4f} (exact {np.linalg.norm((0.8, 0.6, 0.4)):.4f})"
)

# A bar along a mesh edge lists every tetrahedron around that edge as a host.
tets = block.blocks_by_type()[ElementType.TET4].connectivity
pairs = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]].reshape(-1, 2)
edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
edge = edges[np.argmax(counts)]
along = segment_polylines(block, [block.nodes.coords[edge]])
print(
    f"a bar along a mesh edge shared by {counts.max()} tetrahedra: "
    f"{len(along.t)} segment with {along.host_counts[0]} hosts"
)
