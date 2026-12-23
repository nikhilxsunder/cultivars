# filepath: /tests/multivariate/large_dim/test_spillover_guards.py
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
"""Tests for what a spillover table refuses and how it ranks transmitters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.large_dim.spillover import Spillover, SpilloverResult
from cultivars.multivariate.reduced_form.vector_autoregression import VAR


@dataclass(frozen=True)
class _PropertyResult:
    """A closed system by name only: ``ma_representation`` is an array, not a method."""

    names: tuple[str, ...]
    k_endog: int
    nobs: int
    coefficients: npt.NDArray[np.float64]
    sigma_u: npt.NDArray[np.float64]
    resid: npt.NDArray[np.float64]
    ma_representation: npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def table() -> SpilloverResult:
    """A three-variable table in which the second variable drives the first."""
    rng = np.random.default_rng(0)
    y = np.zeros((300, 3))
    a = np.array([[0.5, 0.3, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
    for t in range(1, 300):
        y[t] = a @ y[t - 1] + rng.standard_normal(3)
    return Spillover(VAR(y, order=1).fit(), horizon=10).compute()


def test_a_result_with_a_non_callable_ma_representation_is_refused() -> None:
    """Having the seven names is not enough: the moving-average member must be a method."""
    impostor = _PropertyResult(
        names=("a", "b"),
        k_endog=2,
        nobs=100,
        coefficients=np.zeros((1, 2, 2)),
        sigma_u=np.eye(2),
        resid=np.zeros((100, 2)),
        ma_representation=np.zeros((3, 2, 2)),
    )
    with pytest.raises(SpecificationError, match="not a method"):
        Spillover(impostor)  # ty: ignore[invalid-argument-type]


def test_a_single_variable_system_is_refused() -> None:
    """One variable has nothing to spill to; the table would be a lone 100."""
    y = np.random.default_rng(0).standard_normal((200, 1))
    with pytest.raises(SpecificationError, match="at least two variables"):
        Spillover(VAR(y, order=1).fit())


def test_default_tolerance_keeps_every_positive_net(table: SpilloverResult) -> None:
    """Without a tolerance the list is every variable with ``net > 0``, largest first."""
    expected = tuple(table.names[i] for i in np.argsort(table.net)[::-1] if table.net[i] > 0.0)
    assert table.transmitters() == expected
    assert table.transmitters()[0] == "y2"


def test_tolerance_drops_small_nets(table: SpilloverResult) -> None:
    """A tolerance just under the largest net leaves only the largest."""
    largest = float(table.net.max())
    assert table.transmitters(tolerance=0.999 * largest) == ("y2",)
    assert table.transmitters(tolerance=largest) == ()


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
def test_a_malformed_tolerance_is_refused(table: SpilloverResult, tolerance: float) -> None:
    """The tolerance is a finite, non-negative number of percentage points."""
    with pytest.raises(SpecificationError, match="tolerance must be"):
        table.transmitters(tolerance=tolerance)
