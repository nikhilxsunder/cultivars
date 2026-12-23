# filepath: /tests/multivariate/structural/test_long_memory.py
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
"""Tests for the long-memory volatility autocorrelation and the ratio-test display."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine._core._spectra import _fractional_spectrum

from cultivars.multivariate.structural.stochastic_volatility import (
    _PVALUE_DISPLAY_FLOOR,
    LongMemorySV,
    LongMemorySVResult,
)

_GRID = 2**14


@pytest.fixture(scope="module", params=[False, True], ids=["fractional", "with_ar1"])
def fit(request: pytest.FixtureRequest) -> LongMemorySVResult:
    """A long-memory fit, without and with the AR(1) factor."""
    y = np.random.default_rng(0).standard_normal(400)
    return LongMemorySV(y, short_memory=request.param).fit()


def _by_quadrature(result: LongMemorySVResult, lags: int) -> np.ndarray:
    """The autocorrelation by the midpoint rule, one lag at a time."""
    freqs = np.pi * (np.arange(_GRID) + 0.5) / _GRID
    spectrum = _fractional_spectrum(freqs, d=result.d, sigma2=result.sigma2, phi=result.phi)
    out = np.array([np.mean(spectrum * np.cos(lag * freqs)) for lag in range(lags + 1)])
    return np.asarray(out / out[0])


def test_autocorrelation_matches_the_quadrature_it_replaces(fit: LongMemorySVResult) -> None:
    """The cosine transform gives the same numbers as the lag-by-lag sum."""
    np.testing.assert_allclose(fit.autocorrelation(500), _by_quadrature(fit, 500), atol=1e-12)


def test_autocorrelation_starts_at_one_and_has_the_asked_length(
    fit: LongMemorySVResult,
) -> None:
    """Lag zero is one and the path runs to the requested lag."""
    acf = fit.autocorrelation(50)
    assert acf.shape == (51,)
    assert acf[0] == 1.0


def test_autocorrelation_beyond_the_grid_is_still_served(fit: LongMemorySVResult) -> None:
    """Lags past the transform's length fall back to the direct sum."""
    acf = fit.autocorrelation(_GRID + 2)
    assert acf.shape == (_GRID + 3,)
    assert np.all(np.isfinite(acf))
    freqs = np.pi * (np.arange(_GRID) + 0.5) / _GRID
    spectrum = _fractional_spectrum(freqs, d=fit.d, sigma2=fit.sigma2, phi=fit.phi)
    scale = float(np.mean(spectrum))
    lag = _GRID + 1
    assert acf[lag] == pytest.approx(float(np.mean(spectrum * np.cos(lag * freqs))) / scale)


def test_display_floor_is_four_decimals() -> None:
    """Below the floor a p-value would print as 0.0000, so it prints as a bound."""
    assert _PVALUE_DISPLAY_FLOOR == 1e-4
    assert f"{0.99 * _PVALUE_DISPLAY_FLOOR:.4f}" == "0.0001"
    assert f"{0.4 * _PVALUE_DISPLAY_FLOOR:.4f}" == "0.0000"
