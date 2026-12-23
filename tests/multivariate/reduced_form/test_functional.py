# filepath: /tests/multivariate/reduced_form/test_functional.py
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
"""Tests for the construction checks of the functional VAR."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.reduced_form.functional import FunctionalVAR


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (-1, r"order must be >= 0; got -1\."),
        (1.5, r"order must be an integer; got 1\.5\."),
        (True, r"order must be an integer; got True\."),
    ],
)
def test_functional_var_refuses_a_malformed_order_at_construction(order: int, message: str) -> None:
    """The order is checked with the rest of the specification, not by the factor VAR."""
    curves = np.random.default_rng(0).standard_normal((40, 10))
    with pytest.raises(SpecificationError, match=message):
        FunctionalVAR(curves, order=order)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_functional_var_accepts_a_non_negative_integer_order(order: int) -> None:
    """Order zero, the static projection, stays available."""
    curves = np.random.default_rng(0).standard_normal((40, 10))
    assert FunctionalVAR(curves, order=order).order == order
