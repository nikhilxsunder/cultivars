# filepath: /tests/multivariate/large_dim/test_factor_augmented.py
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
"""Tests that cleaning rotates the FAVAR's factor space without changing its fit."""

from __future__ import annotations

import numpy as np
import pytest

from cultivars.multivariate.large_dim.factor_augmented import FAVAR, FAVARResult


def _fits(seed: int) -> tuple[FAVARResult, FAVARResult]:
    """The same panel fitted without and with the slow-block cleaning."""
    rng = np.random.default_rng(seed)
    n, width = 300, 30
    factor, rate = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        factor[t] = 0.7 * factor[t - 1] + rng.standard_normal()
        rate[t] = 0.5 * rate[t - 1] + 0.3 * factor[t] + rng.standard_normal()
    panel = np.outer(factor, rng.uniform(0.5, 1.5, width)) + 0.5 * rng.standard_normal((n, width))
    panel[:, 15:] += 0.6 * rate[:, None]
    names = tuple(f"x{i + 1}" for i in range(width))
    plain = FAVAR(panel, rate, n_factors=2, order=1, panel_names=names).fit()
    cleaned = FAVAR(panel, rate, n_factors=2, order=1, slow=names[:15], panel_names=names).fit()
    return plain, cleaned


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cleaning_leaves_the_common_component_and_fit_unchanged(seed: int) -> None:
    """The fitted panel and the per-series fit do not depend on the cleaning."""
    plain, cleaned = _fits(seed)
    assert not plain.cleaned
    assert cleaned.cleaned
    np.testing.assert_allclose(
        cleaned.common_component(), plain.common_component(), rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(cleaned.r2, plain.r2, rtol=0.0, atol=1e-10)


def test_cleaning_does_change_the_factors() -> None:
    """The invariance is not vacuous: the factor scores themselves are rotated."""
    plain, cleaned = _fits(0)
    assert float(np.max(np.abs(cleaned.scores - plain.scores))) > 1e-3
