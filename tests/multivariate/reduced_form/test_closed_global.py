# filepath: /tests/multivariate/reduced_form/test_closed_global.py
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
"""Tests for the closed global VAR: diagnostics and construction checks."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.reduced_form.closed_global import GVAR
from cultivars.multivariate.reduced_form.error_correction import VECMX
from cultivars.multivariate.reduced_form.vector_autoregression import VARX, VARXResult


def test_exogeneity_table_reports_a_rank_zero_unit() -> None:
    """The table lists a rank-zero model among the units it cannot test."""
    rng = np.random.default_rng(0)
    world, satellite = np.zeros(400), np.zeros(400)
    for t in range(1, 400):
        world[t] = world[t - 1] + rng.standard_normal()
        gap = world[t - 1] - satellite[t - 1]
        satellite[t] = satellite[t - 1] + 0.3 * gap + 0.5 * rng.standard_normal()

    units = [
        VECMX(world[:, None], satellite[:, None], order=1, rank=0).fit(),
        VECMX(satellite[:, None], world[:, None], order=1, rank=1).fit(),
    ]
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    model = GVAR(units, weights, variable_labels=["p", "p"], unit_names=("world", "satellite"))
    table = model.solve().exogeneity_table()

    assert dict(table.metadata)["Tested"] == "1"
    assert [row[0] for row in table.rows] == ["satellite"]
    assert table.notes[-1] == "Untestable units fitted in levels or at rank zero: ('world',)."


def _unit(k_endog: int, k_exog: int, seed: int = 0) -> VARXResult:
    """Fit a small conditional VAR with the given block sizes.

    Args:
        k_endog: Modelled variables.
        k_exog: Foreign variables.
        seed: Generator seed.

    Returns:
        The fitted unit.
    """
    rng = np.random.default_rng(seed)
    return VARX(
        rng.standard_normal((200, k_endog)), rng.standard_normal((200, k_exog)), order=1
    ).fit()


_SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])


@pytest.mark.parametrize("n_units", [0, 1])
def test_gvar_needs_two_units_to_link(n_units: int) -> None:
    """One unit has nothing to link to; it used to fail on the weight rows instead."""
    units = [_unit(1, 1)] * n_units
    weights = np.zeros((n_units, n_units))
    with pytest.raises(SpecificationError, match=f"at least two units; got {n_units}"):
        GVAR(units, weights, variable_labels=["p"] * n_units)


def test_gvar_refuses_a_label_repeated_within_one_unit() -> None:
    """Two variables of one unit under one label would be averaged as a single variable."""
    units = [_unit(2, 2, seed=0), _unit(2, 2, seed=1)]
    with pytest.raises(SpecificationError, match="unit 'home' carries a variable label more"):
        GVAR(
            units,
            _SWAP,
            variable_labels=["p", "p", "p", "q"],
            unit_names=("home", "abroad"),
        )


def test_gvar_accepts_a_label_shared_across_units() -> None:
    """The same label in two units is the design: it marks the same variable."""
    units = [_unit(2, 2, seed=0), _unit(2, 2, seed=1)]
    model = GVAR(units, _SWAP, variable_labels=["p", "q", "p", "q"])
    assert model.unit_of_column == (0, 0, 1, 1)


def test_gvar_refuses_a_unit_whose_foreign_block_is_the_wrong_width() -> None:
    """A unit with two modelled and one foreign variable used to die in a matrix product."""
    units = [_unit(2, 1, seed=0), _unit(2, 2, seed=1)]
    with pytest.raises(SpecificationError, match="unit 'unit1' has 2 modelled and 1 foreign"):
        GVAR(units, _SWAP, variable_labels=["p", "q", "p", "q"])
