# filepath: /tests/multivariate/large_dim/test_factor_volatility.py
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
"""Tests for the posterior quantiles of the factor loadings."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.large_dim.factor_volatility import FactorSV, FactorSVResult


@pytest.fixture(scope="module")
def fit() -> FactorSVResult:
    """A two-factor fit on four series."""
    rng = np.random.default_rng(1)
    factors = rng.standard_normal((250, 2))
    lam = np.array([[1.0, 0.0], [0.5, 1.0], [0.7, -0.3], [0.2, 0.6]])
    y = factors @ lam.T + 0.4 * rng.standard_normal((250, 4))
    return FactorSV(y, n_factors=2).fit(n_draws=200, n_burn=50, seed=0)


def test_default_levels_bracket_the_median(fit: FactorSVResult) -> None:
    """The default is a 68% band around the median, one slice per level."""
    low, mid, high = fit.loading_quantiles()
    assert low.shape == mid.shape == high.shape == fit.loadings.shape
    assert np.all(low <= mid)
    assert np.all(mid <= high)


def test_quantiles_are_those_of_the_kept_draws(fit: FactorSVResult) -> None:
    """Each slice is the cellwise quantile of ``loading_draws``."""
    levels = (0.05, 0.5, 0.95)
    np.testing.assert_array_equal(
        fit.loading_quantiles(quantiles=levels),
        np.quantile(fit.loading_draws, levels, axis=0),
    )


def test_identified_cells_have_no_spread(fit: FactorSVResult) -> None:
    """The unit diagonal and the zero above it are the same at every level."""
    low, _, high = fit.loading_quantiles()
    assert low[0, 0] == high[0, 0] == 1.0
    assert low[1, 1] == high[1, 1] == 1.0
    assert low[0, 1] == high[0, 1] == 0.0
    assert high[2, 0] > low[2, 0]


@pytest.mark.parametrize("levels", [(0.5, 1.5), (0.0,), (-0.1, 0.5)])
def test_levels_outside_the_unit_interval_are_refused(
    fit: FactorSVResult, levels: tuple[float, ...]
) -> None:
    """A level that is not a probability raises the package error."""
    with pytest.raises(SpecificationError):
        fit.loading_quantiles(quantiles=levels)
