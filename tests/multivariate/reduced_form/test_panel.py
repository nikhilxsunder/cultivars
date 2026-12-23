# filepath: /tests/multivariate/reduced_form/test_panel.py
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
"""Tests for the panel VAR result: portmanteau degrees of freedom and read-only arrays.

Unit dummies are not dynamic regressors, so they are not charged against the
portmanteau statistic; charged like lags they left no degrees of freedom at
any reasonable lag count once the cross-section was wide. A fitted result is
a record, so neither its arrays nor the per-unit views cut from them can be
written through.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cultivars.multivariate.reduced_form.panel import PanelVAR, PanelVARResult


def _units(n_units: int, nobs: int = 80) -> list[npt.NDArray[np.float64]]:
    """Simulate stable VAR(1) units with unit-specific levels.

    Args:
        n_units: Units in the panel.
        nobs: Observations per unit.

    Returns:
        One ``(nobs, 2)`` array per unit.
    """
    rng = np.random.default_rng(0)
    units = []
    for _ in range(n_units):
        level = 2.0 * rng.standard_normal(2)
        y = np.zeros((nobs, 2))
        for t in range(1, nobs):
            y[t] = level + 0.5 * y[t - 1] + rng.standard_normal(2)
        units.append(y)
    return units


def _fixed(n_units: int) -> PanelVARResult:
    """Fit a fixed-effects panel VAR(1)."""
    return PanelVAR(_units(n_units), order=1).fit()


@pytest.mark.parametrize("n_units", [6, 50])
def test_panel_portmanteau_charges_the_lags_not_the_unit_dummies(n_units: int) -> None:
    """The degrees of freedom are ``k*k*lags - k*(k*order)`` whatever the cross-section."""
    res = _fixed(n_units)
    assert res.design.shape[1] == n_units + 2
    assert res._portmanteau_regressors == 2
    test = res.portmanteau_test(4)
    assert test.df == 2 * 2 * 4 - 2 * 2
    assert 0.0 <= test.pvalue <= 1.0


def test_panel_portmanteau_does_not_reject_a_correctly_specified_panel() -> None:
    """On VAR(1) data fitted as a VAR(1) the residuals pass at the five percent level."""
    assert _fixed(50).portmanteau_test(4).pvalue > 0.05


def test_panel_portmanteau_charges_the_pooled_terms_without_unit_effects() -> None:
    """Without dummies the design is charged whole, as on a single-unit VAR."""
    res = PanelVAR(_units(6), order=1, effects="none", trend="c").fit()
    assert res._portmanteau_regressors == res.design.shape[1] == 3
    assert res.portmanteau_test(4).df == 2 * 2 * 4 - 2 * 3


def test_panel_result_arrays_are_read_only() -> None:
    """Assigning into a result array raises instead of changing the fitted record."""
    res = _fixed(6)
    for name in ("endog", "resid", "fittedvalues", "design", "sigma_u", "coefficients"):
        array = getattr(res, name)
        with pytest.raises(ValueError, match="read-only"):
            array[(0,) * array.ndim] = 99.0


@pytest.mark.parametrize("accessor", ["unit_series", "unit_residuals"])
def test_panel_unit_views_cannot_corrupt_the_result(accessor: str) -> None:
    """A per-unit view is a slice of the result's own array and is read-only with it."""
    res = _fixed(6)
    view = getattr(res, accessor)("unit2")
    before = view.copy()
    with pytest.raises(ValueError, match="read-only"):
        view[0, 0] = 99.0
    np.testing.assert_array_equal(getattr(res, accessor)("unit2"), before)
