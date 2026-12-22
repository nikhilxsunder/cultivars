# filepath: /tests/multivariate/nonlinear/test_time_varying.py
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
"""Tests for the chain diagnostics of the structural TVP-VAR view."""

from __future__ import annotations

import numpy as np

from cultivars.multivariate.nonlinear.time_varying import TVPSVAR, TVPVAR


def test_tvp_svar_convergence_reports_the_source_chain() -> None:
    """The structural view assesses the reduced form's draws; it used to raise."""
    y = np.random.default_rng(0).standard_normal((120, 2))
    source = TVPVAR(y, order=1, training=30).fit(n_draws=40, n_burn=10, seed=0)
    structural = TVPSVAR(source).identify()
    report = structural.convergence()
    reference = source.convergence()
    assert report.names == reference.names
    np.testing.assert_allclose(report.rhat, reference.rhat)


def test_tvp_svar_convergence_pools_independent_chains() -> None:
    """Further structural views from other seeds are pooled as additional chains."""
    y = np.random.default_rng(0).standard_normal((120, 2))
    views = [
        TVPSVAR(TVPVAR(y, order=1, training=30).fit(n_draws=40, n_burn=10, seed=seed)).identify()
        for seed in (0, 1)
    ]
    report = views[0].convergence(views[1])
    assert len(report.names) == len(views[0].convergence().names)
