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

from fractions import Fraction

import numpy as np
import pytest

from shapemesh import Algorithm2D, Algorithm3D, MeshSettings


def test_defaults():
    s = MeshSettings()
    assert s.element_size is None
    assert s.order == 1
    assert s.optimize is True
    assert s.algorithm_2d is None
    assert s.algorithm_3d is None
    assert s.advanced == ()


def test_element_size_validation():
    assert MeshSettings(element_size=0.5).element_size == 0.5
    assert MeshSettings(element_size=Fraction(1, 2)).element_size == 0.5
    with pytest.raises(ValueError):
        MeshSettings(element_size=0)
    with pytest.raises(ValueError):
        MeshSettings(element_size=-1)


@pytest.mark.parametrize(
    "value",
    [Fraction(1, 10**400), 10**1000],
    ids=["underflow", "overflow"],
)
def test_element_size_validates_converted_float(value):
    with pytest.raises(ValueError):
        MeshSettings(element_size=value)


def test_order_validation():
    assert MeshSettings(order=5).order == 5
    numpy_order = MeshSettings(order=np.int64(2)).order
    assert numpy_order == 2
    assert type(numpy_order) is int
    for bad in (0, 6, 2.5, True, "3"):
        with pytest.raises(ValueError):
            MeshSettings(order=bad)


def test_optimize_must_be_bool():
    with pytest.raises(ValueError):
        MeshSettings(optimize=1)


def test_verbose_defaults_false_and_must_be_bool():
    assert MeshSettings().verbose is False
    assert MeshSettings(verbose=True).verbose is True
    with pytest.raises(ValueError):
        MeshSettings(verbose=1)


def test_algorithm_enums():
    assert Algorithm2D.DELAUNAY == 5
    assert Algorithm2D.QUASI_STRUCTURED_QUAD == 11
    assert Algorithm3D.HXT == 10
    s = MeshSettings(algorithm_2d=Algorithm2D.DELAUNAY, algorithm_3d=Algorithm3D.HXT)
    assert s.algorithm_2d is Algorithm2D.DELAUNAY
    with pytest.raises(ValueError):
        MeshSettings(algorithm_2d=Algorithm3D.HXT)  # wrong enum type


def test_advanced_validation():
    s = MeshSettings(advanced=(("Mesh.MinimumCirclePoints", 8),))
    assert s.advanced == (("Mesh.MinimumCirclePoints", 8),)
    with pytest.raises(ValueError):
        MeshSettings(advanced=(("Mesh.X", True),))  # bool value rejected
    with pytest.raises(ValueError):
        MeshSettings(advanced=(("not a pair",),))


def test_with_revalidates():
    s = MeshSettings(order=2)
    s2 = s.with_(order=3)
    assert s.order == 2  # original is unchanged (frozen)
    assert s2.order == 3
    with pytest.raises(ValueError):
        s.with_(order=10)
    with pytest.raises(TypeError):
        s.with_(nonsense=1)  # unknown field


def test_frozen():
    s = MeshSettings()
    with pytest.raises(AttributeError):
        s.order = 3
