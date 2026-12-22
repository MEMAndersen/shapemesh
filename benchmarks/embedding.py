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
# ruff: noqa: T201
"""Benchmark `segment_polylines` on a TET10 cube with diagonal bars.

Bars run between random points on opposite faces, so they cross the cube diagonally
(the worst case for bounding-box search). Use ``--size`` to set the mesh size and
``--bars`` the number of bars; meshing time is reported separately.
"""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from shapemesh import Box, ElementType, MeshSettings, Vec3, build, segment_polylines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=float, default=0.05, help="mesh size on the unit cube")
    parser.add_argument("--bars", type=int, default=10_000, help="number of bars")
    parser.add_argument("--points", type=int, default=3, help="points per bar")
    args = parser.parse_args()

    start = perf_counter()
    mesh = build(
        Box(origin=Vec3(0, 0, 0), dx=1, dy=1, dz=1, label="b"), MeshSettings(args.size, order=2)
    )
    n_tets = len(mesh.blocks_by_type()[ElementType.TET10].element_tags)
    print(f"meshed {n_tets:,} TET10 in {perf_counter() - start:.1f} s")

    rng = np.random.default_rng(20261210)
    t = np.linspace(0.0, 1.0, args.points)[None, :, None]
    a = np.column_stack([rng.random((args.bars, 2)), np.zeros(args.bars)])
    b = np.column_stack([rng.random((args.bars, 2)), np.ones(args.bars)])
    wobble = 0.05 * rng.standard_normal((args.bars, args.points, 3))
    wobble[:, [0, -1]] = 0.0
    bars = np.clip(a[:, None] + t * (b - a)[:, None] + wobble, 0.0, 1.0)

    start = perf_counter()
    segments = segment_polylines(mesh, list(bars))
    elapsed = perf_counter() - start
    print(
        f"segmented {args.bars:,} bars into {len(segments.t):,} segments in {elapsed:.2f} s "
        f"({segments.shared.sum():,} shared, {segments.outside.sum():,} outside)"
    )


if __name__ == "__main__":
    main()
