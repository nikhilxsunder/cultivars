# filepath: /tests/multivariate/reduced_form/test_term_structure.py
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
"""Tests for the factor standard deviations of the Nelson-Siegel results."""

from __future__ import annotations

import numpy as np

from cultivars.multivariate.reduced_form.term_structure import (
    DynamicNelsonSiegelResult,
    TimeVaryingNelsonSiegelResult,
)

_COV = np.tile(np.diag([4.0, 9.0, -1e-18]), (30, 1, 1))
_MATURITIES = np.array([1.0, 2.0, 5.0, 10.0])


def test_dns_factor_stderr_is_the_clipped_root_of_the_diagonal() -> None:
    """Standard deviations are roots of the diagonal, with rounding negatives at zero."""
    res = DynamicNelsonSiegelResult(
        panel=np.zeros((30, 4)),
        maturities=_MATURITIES,
        decay=0.6,
        decay_fixed=True,
        mu=np.zeros(3),
        ar=np.full(3, 0.9),
        state_innovation_cov=np.eye(3),
        measurement_var=np.full(4, 0.01),
        factors=np.zeros((30, 3)),
        factor_cov=_COV,
        llf=0.0,
        nobs=30,
        n_params=16.0,
    )
    assert res.factor_stderr.shape == (30, 3)
    np.testing.assert_array_equal(res.factor_stderr[0], [2.0, 3.0, 0.0])


def test_time_varying_factor_stderr_matches_the_dns_convention() -> None:
    """The time-varying result reads its covariance the same way."""
    res = TimeVaryingNelsonSiegelResult(
        panel=np.zeros((30, 4)),
        maturities=_MATURITIES,
        mu=np.zeros(3),
        ar=np.full(3, 0.9),
        state_innovation_cov=np.eye(3),
        measurement_var=np.full(4, 0.01),
        log_decay_mean=float(np.log(0.6)),
        decay_ar=0.9,
        decay_sd=0.1,
        factors=np.zeros((30, 3)),
        factor_cov=_COV,
        log_decay=np.full(30, np.log(0.6)),
        log_decay_std=np.full(30, 0.1),
        llf=0.0,
        filter="unscented",
        nobs=30,
        n_params=19.0,
    )
    np.testing.assert_array_equal(res.factor_stderr[-1], [2.0, 3.0, 0.0])
