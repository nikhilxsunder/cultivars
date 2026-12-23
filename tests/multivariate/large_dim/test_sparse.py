# filepath: /tests/multivariate/large_dim/test_sparse.py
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
"""Tests of what the nonconvex penalties do to the support of a sparse VAR.

The module example shows MCP keeping half the lasso's nonzeros on one seed.
Across seeds the ratio runs from one to a little over two, so "half" is not
a property of the estimators. What holds on every seed is asserted here:
the nonconvex penalties never keep more than the lasso, and MCP stays close
to the true support.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.typing import Penalty

from cultivars.multivariate.large_dim.sparse import SparseVAR

_K = 6
_TRUE_NONZEROS = _K + 2


def _two_link_panel(seed: int, n: int = 300) -> npt.NDArray[np.float64]:
    """A diagonal VAR(1) with two off-diagonal links: eight true nonzeros."""
    rng = np.random.default_rng(seed)
    first = 0.5 * np.eye(_K)
    first[1, 0], first[3, 2] = 0.3, -0.3
    y = np.zeros((n, _K))
    for t in range(1, n):
        y[t] = first @ y[t - 1] + rng.standard_normal(_K)
    return y


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("penalty", ["scad", "mcp"])
def test_nonconvex_penalties_keep_no_more_than_the_lasso(seed: int, penalty: Penalty) -> None:
    """At their own cross-validated levels, SCAD and MCP are at least as sparse."""
    y = _two_link_panel(seed)
    lasso = SparseVAR(y, order=1).fit(penalty="lasso")
    nonconvex = SparseVAR(y, order=1).fit(penalty=penalty)
    assert nonconvex.n_nonzero <= lasso.n_nonzero


@pytest.mark.parametrize("seed", range(8))
def test_mcp_stays_near_the_true_support(seed: int) -> None:
    """MCP keeps the eight true coefficients and at most two false ones."""
    fit = SparseVAR(_two_link_panel(seed), order=1).fit(penalty="mcp")
    assert _TRUE_NONZEROS <= fit.n_nonzero <= _TRUE_NONZEROS + 2
    lag = fit.coefficients[0]
    assert np.all(np.abs(np.diag(lag)) > 0.0)
    assert abs(lag[1, 0]) > 0.0
    assert abs(lag[3, 2]) > 0.0
