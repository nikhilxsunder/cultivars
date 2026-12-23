# filepath: /tests/univariate/test_smooth_transition.py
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
"""Tests for the transition weight and the speed in the variable's own units."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cultivars.univariate.smooth_transition import (
    _EXPONENT_CLIP,
    ESTAR,
    LSTAR,
    STARResult,
    _transition_weight,
)


def _logistic_series(n: int = 600, seed: int = 0) -> npt.NDArray[np.float64]:
    """An AR(1) whose coefficient switches logistically on its own lag."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        w = 1.0 / (1.0 + np.exp(-10.0 * y[t - 1]))
        y[t] = (0.6 - 1.0 * w) * y[t - 1] + 0.3 * rng.standard_normal()
    return y


@pytest.fixture(scope="module")
def logistic_fit() -> STARResult:
    """An LSTAR(1) fit."""
    return LSTAR(_logistic_series(), order=1).fit()


@pytest.fixture(scope="module")
def exponential_fit() -> STARResult:
    """An ESTAR(1) fit on the same series."""
    return ESTAR(_logistic_series(), order=1).fit()


def test_gamma_original_undoes_the_standardization(
    logistic_fit: STARResult, exponential_fit: STARResult
) -> None:
    """The speed in the variable's units reproduces the weights without the scale."""
    distance = logistic_fit.threshold_values - logistic_fit.threshold
    exponent = np.clip(logistic_fit.gamma_original * distance, -_EXPONENT_CLIP, _EXPONENT_CLIP)
    np.testing.assert_allclose(
        1.0 / (1.0 + np.exp(-exponent)), logistic_fit.regime_weight, rtol=0.0, atol=1e-12
    )
    distance = exponential_fit.threshold_values - exponential_fit.threshold
    exponent = np.clip(exponential_fit.gamma_original * distance**2, 0.0, _EXPONENT_CLIP)
    np.testing.assert_allclose(
        1.0 - np.exp(-exponent), exponential_fit.regime_weight, rtol=0.0, atol=1e-12
    )


def test_gamma_original_scales_by_the_power_of_the_argument(
    logistic_fit: STARResult, exponential_fit: STARResult
) -> None:
    """Logistic speeds divide by the scale; exponential ones by its square."""
    assert logistic_fit.gamma_original == pytest.approx(
        logistic_fit.gamma / logistic_fit.transition_scale
    )
    assert exponential_fit.gamma_original == pytest.approx(
        exponential_fit.gamma / exponential_fit.transition_scale**2
    )


def test_single_point_weight_matches_the_path(logistic_fit: STARResult) -> None:
    """``_weight_at`` and ``regime_weight`` evaluate the same function."""
    for index in (0, 57, -1):
        z = float(logistic_fit.threshold_values[index])
        assert logistic_fit._weight_at(z) == pytest.approx(
            float(logistic_fit.regime_weight[index]), abs=1e-15
        )


@pytest.mark.parametrize("transition", ["logistic", "exponential"])
def test_weights_saturate_without_overflow(transition: str) -> None:
    """Arguments far past the clip return exact limits and raise no warning."""
    u = np.array([-1e6, -1.0, 0.0, 1.0, 1e6])
    with np.errstate(over="raise", invalid="raise"):
        weights = _transition_weight(u, 1e6, transition)
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    assert weights[-1] == pytest.approx(1.0, abs=1e-15)
    assert weights[2] == pytest.approx(0.5 if transition == "logistic" else 0.0)
