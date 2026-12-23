# filepath: /tests/multivariate/reduced_form/test_functional_messages.py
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
"""Tests that a functional VAR reports a short sample in its own terms."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import DimensionError

from cultivars.multivariate.reduced_form.functional import FunctionalVAR


def test_too_few_curves_is_reported_without_bayesian_advice() -> None:
    """The refusal names curves, order and factors, not a prior no curve model takes."""
    rng = np.random.default_rng(0)
    curves, grid = rng.standard_normal((6, 12)), np.linspace(1.0, 10.0, 12)
    with pytest.raises(DimensionError) as caught:
        FunctionalVAR(curves, grid, order=2, basis="fpca", n_components=3).fit()
    message = str(caught.value)
    assert "6 curves are too few for a VAR(2) on 3 factor scores" in message
    assert "prior" not in message
    assert isinstance(caught.value.__cause__, DimensionError)
