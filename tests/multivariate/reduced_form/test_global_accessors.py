# filepath: /tests/multivariate/reduced_form/test_global_accessors.py
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Tests for the names a global VAR exposes before and after it is solved."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.reduced_form.closed_global import (
    _LINKAGE_CONDITION_LIMIT,
    GVAR,
)
from cultivars.multivariate.reduced_form.error_correction import VECMX
from cultivars.multivariate.reduced_form.vector_autoregression import VARX, VARXResult


def _units() -> list[VARXResult]:
    """Two one-variable units, each with the other as its foreign variable."""
    y = np.random.default_rng(0).standard_normal((200, 2))
    return [VARX(y[:, [i]], y[:, [1 - i]], order=1).fit() for i in (0, 1)]


_SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])


def test_names_are_available_before_solving() -> None:
    """The model reports the global labels the solved system will carry."""
    system = GVAR(_units(), _SWAP, variable_labels=["p", "q"], unit_names=("us", "eu"))
    assert system.unit_names == ("us", "eu")
    assert system.names == ("us.p", "eu.q")
    assert system.solve().names == system.names


def test_default_unit_names_are_numbered() -> None:
    """Unnamed units are ``unit1, unit2, ...`` on the model as on the result."""
    system = GVAR(_units(), _SWAP, variable_labels=["p", "p"])
    assert system.unit_names == ("unit1", "unit2")
    assert system.solve().unit_names == system.unit_names


def test_unit_returns_the_fitted_unit_by_name() -> None:
    """``unit(name)`` is the object that was passed in, not a copy."""
    units = _units()
    solved = GVAR(units, _SWAP, variable_labels=["p", "p"], unit_names=("us", "eu")).solve()
    assert solved.unit("us") is units[0]
    assert solved.unit("eu") is units[1]
    with pytest.raises(SpecificationError, match="unknown unit 'uk'"):
        solved.unit("uk")


def test_exogeneity_table_labels_rows_with_the_foreign_variable_names() -> None:
    """The variable column is the unit's own ``exog_names``, one row per test."""
    rng = np.random.default_rng(0)
    world, sat = np.zeros(400), np.zeros(400)
    for t in range(1, 400):
        world[t] = world[t - 1] + rng.standard_normal()
        sat[t] = sat[t - 1] - 0.3 * (sat[t - 1] - world[t - 1]) + rng.standard_normal()
    units = [
        VECMX(world[:, None], sat[:, None], order=2, rank=1, exog_names=("sat_star",)).fit(),
        VECMX(sat[:, None], world[:, None], order=2, rank=1, exog_names=("world_star",)).fit(),
    ]
    solved = GVAR(units, _SWAP, variable_labels=["p", "p"], unit_names=("world", "sat")).solve()
    rows = solved.exogeneity_table().rows
    assert [(row[0], row[1]) for row in rows] == [("world", "sat_star"), ("sat", "world_star")]
    for unit in ("world", "sat"):
        (test,) = solved.weak_exogeneity_test(unit)
        assert test.null.startswith(solved.unit(unit).exog_names[0])


def test_linkage_limit_is_the_documented_threshold() -> None:
    """The summary's ill-conditioning flag reads one named constant."""
    assert _LINKAGE_CONDITION_LIMIT == 1e8
