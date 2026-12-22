# filepath: /tests/multivariate/structural/test_non_gaussian.py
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
"""Tests for the shock moments the non-Gaussian identification reports."""

from __future__ import annotations

import numpy as np

from cultivars.multivariate.reduced_form.vector_autoregression import VAR
from cultivars.multivariate.structural.non_gaussian import NonGaussianSVAR


def test_reported_skewness_and_kurtosis_are_those_of_the_reported_shocks() -> None:
    """Both moments match the ordered, signed shocks the result returns, column by column."""
    rng = np.random.default_rng(0)
    shocks = np.column_stack(
        [
            rng.exponential(1.0, 600) - 1.0,
            rng.standard_t(5, 600),
            rng.uniform(-1.7, 1.7, 600),
        ]
    )
    mixing = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, -0.4, 1.0]])
    y = np.zeros((600, 3))
    for t in range(1, 600):
        y[t] = 0.3 * y[t - 1] + shocks[t] @ mixing.T
    svar = NonGaussianSVAR(VAR(y, order=1).fit()).identify()
    recovered = svar.structural_shocks()
    # The scheme reads the moments from shocks scaled to unit sample second
    # moment; the returned shocks carry the covariance's degrees-of-freedom
    # scaling, so they are put on that scale before the comparison.
    recovered = recovered / np.sqrt((recovered**2).mean(axis=0))
    diagnostics = dict(svar.diagnostics)
    skewness = [float(value) for value in diagnostics["Skewness"].split(", ")]
    kurtosis = [float(value) for value in diagnostics["Excess kurtosis"].split(", ")]
    np.testing.assert_allclose(skewness, (recovered**3).mean(axis=0), atol=5e-3)
    np.testing.assert_allclose(kurtosis, (recovered**4).mean(axis=0) - 3.0, atol=5e-3)
    assert list(np.abs(kurtosis)) == sorted(np.abs(kurtosis), reverse=True)
