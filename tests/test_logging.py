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
"""Logging of a build, and the Ctrl-C handler that Gmsh replaces."""

import logging
import signal

import pytest

from shapemesh import BuildError, MeshSettings, Rectangle, Vec3, build, builder

SQUARE = Rectangle(origin=Vec3(0, 0), dx=1, dy=1, label="square")


def test_build_logs_the_size_of_the_mesh(caplog):
    caplog.set_level(logging.INFO, logger="shapemesh")
    mesh = build(SQUARE, MeshSettings(0.5))
    (record,) = caplog.records
    assert record.name == "shapemesh.builder"
    assert record.levelno == logging.INFO
    size = f"meshed 1 shapes: {mesh.num_nodes} nodes, {mesh.num_elements} elements, "
    assert record.getMessage().startswith(size)


def test_gmsh_warnings_are_logged(caplog, monkeypatch):
    original = builder._build_mesh

    def with_warning(gmsh, shapes, settings):
        gmsh.logger.write("something is off", "warning")
        return original(gmsh, shapes, settings)

    monkeypatch.setattr(builder, "_build_mesh", with_warning)
    build(SQUARE, MeshSettings(0.5))
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [
        "Gmsh: something is off"
    ]


def test_no_handlers_or_levels_are_set():
    logger = logging.getLogger("shapemesh")
    assert not logger.handlers
    assert logger.level == logging.NOTSET


@pytest.mark.parametrize("fails", [False, True])
def test_the_ctrl_c_handler_is_put_back(monkeypatch, fails):
    def fail(gmsh, shapes, settings):
        raise Exception("no mesh")

    def handler(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, handler)
    try:
        if fails:
            monkeypatch.setattr(builder, "_build_mesh", fail)
            with pytest.raises(BuildError):
                build(SQUARE, MeshSettings(0.5))
        else:
            build(SQUARE, MeshSettings(0.5))
        assert signal.getsignal(signal.SIGINT) is handler
    finally:
        signal.signal(signal.SIGINT, previous)
