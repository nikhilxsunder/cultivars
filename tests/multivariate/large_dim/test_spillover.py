# filepath: /tests/multivariate/large_dim/test_spillover.py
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
"""Tests for the Diebold-Yilmaz spillover table."""

from __future__ import annotations

import re

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.large_dim.spillover import Spillover
from cultivars.multivariate.reduced_form.vector_autoregression import VAR


@pytest.mark.parametrize(
    ("horizon", "message"),
    [
        (2.5, "horizon must be an integer; got 2.5."),
        (True, "horizon must be an integer; got True."),
        (0, "horizon must be >= 1; got 0."),
    ],
    ids=["fractional", "boolean", "zero"],
)
def test_rejects_a_horizon_that_is_not_a_positive_integer(horizon: object, message: str) -> None:
    """Refuse a fractional or boolean horizon instead of truncating it."""
    fit = VAR(np.random.default_rng(0).standard_normal((150, 2)), order=1).fit()
    with pytest.raises(SpecificationError, match=re.escape(message)):
        Spillover(fit, horizon=horizon)  # type: ignore[arg-type]  # invalid on purpose
