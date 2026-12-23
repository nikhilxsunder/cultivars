# filepath: /tests/multivariate/reduced_form/test_mixed_frequency.py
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
"""Tests for the aggregation identity and the MIDAS constructor's error order."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine._core._polynomials import _aggregation_weights
from cultivars_engine.exceptions import DimensionError, NumericalError
from cultivars_engine.typing import Frequency

from cultivars.multivariate.reduced_form.mixed_frequency import MFVAR, MIDASVAR


@pytest.mark.parametrize("kinds", [("high", "flow"), ("high", "stock"), ("flow", "flow")])
@pytest.mark.parametrize("period", [3, 4])
def test_implied_low_frequency_matches_the_windowed_definition(
    kinds: tuple[Frequency, Frequency], period: int
) -> None:
    """Each entry is the weights applied to the trailing window, newest first."""
    rng = np.random.default_rng(0)
    coefficients, sigma = np.array([[[0.5, 0.1], [0.0, 0.4]]]), np.eye(2)
    nobs = 20 * period
    y = np.full((nobs, 2), np.nan)
    for column, kind in enumerate(kinds):
        if kind == "high":
            y[:, column] = rng.standard_normal(nobs)
        else:
            y[period - 1 :: period, column] = rng.standard_normal(20)
    res = MFVAR(coefficients, sigma, kinds=list(kinds), period=period).smooth(y)
    out = res.implied_low_frequency()
    assert out.shape == (nobs, 2)
    assert np.all(np.isnan(out[: period - 1]))
    for column, kind in enumerate(kinds):
        w = _aggregation_weights(kind, period, weights=None)
        for t in range(period - 1, nobs):
            window = res.endog[t - period + 1 : t + 1, column][::-1]
            assert out[t, column] == pytest.approx(float(w @ window), abs=1e-12)


def test_midas_reports_a_bad_endog_as_endog() -> None:
    """A malformed endogenous panel is named as such, whatever ``exog_high`` holds."""
    x = np.random.default_rng(0).standard_normal((360, 1))
    with pytest.raises(NumericalError, match="endog"):
        MIDASVAR(np.full((120, 2), np.nan), x, order=1, period=3)
    with pytest.raises(DimensionError, match="endog must be two-dimensional"):
        MIDASVAR(np.zeros((120, 2, 2)), x, order=1, period=3)
    # A bad endog with a misaligned exog_high still reports the endog.
    with pytest.raises(DimensionError, match="endog must be two-dimensional"):
        MIDASVAR(np.zeros((120, 2, 2)), x[:100], order=1, period=3)


def test_midas_still_reports_a_misaligned_exog_high() -> None:
    """With a good endogenous panel, the exogenous misalignment is the error."""
    y = np.random.default_rng(0).standard_normal((120, 2))
    x = np.random.default_rng(1).standard_normal((350, 1))
    with pytest.raises(DimensionError, match="exog_high"):
        MIDASVAR(y, x, order=1, period=3)
