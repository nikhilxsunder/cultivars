# filepath: /tests/multivariate/structural/test_sign_zero_clash.py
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
"""Tests that a set-identified scheme refuses a sign and a zero on one cell."""

from __future__ import annotations

import numpy as np
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.reduced_form.vector_autoregression import VAR, VARResult
from cultivars.multivariate.structural.set_identification import SetIdentifiedSVAR


@pytest.fixture(scope="module")
def reduced_form() -> VARResult:
    """A three-variable VAR(1)."""
    y = np.random.default_rng(0).standard_normal((200, 3))
    return VAR(y, order=1, names=("gdp", "infl", "rate")).fit()


def test_sign_and_zero_on_the_same_lead_are_refused(reduced_form: VARResult) -> None:
    """The pair binds only at exactly zero, so it is refused and the cell is named."""
    with pytest.raises(SpecificationError, match="gdp at lead 0"):
        SetIdentifiedSVAR(reduced_form, {"gdp": "+"}, zeros={"gdp": [0]})
    with pytest.raises(SpecificationError, match="both signed and zero"):
        SetIdentifiedSVAR(
            reduced_form, {"gdp": "+", "rate": "-"}, zeros={"rate": [1]}, horizons=(0, 1)
        )


def test_a_zero_outside_the_signed_leads_is_accepted(reduced_form: VARResult) -> None:
    """A zero at a lead where the sign does not hold is a different restriction."""
    model = SetIdentifiedSVAR(reduced_form, {"gdp": "+"}, zeros={"gdp": [3]}, horizons=(0, 1))
    assert model._zero_cells == ((0, 3),)


def test_a_zero_on_an_unsigned_variable_is_accepted(reduced_form: VARResult) -> None:
    """Signing one variable and zeroing another is the ordinary case."""
    model = SetIdentifiedSVAR(reduced_form, {"gdp": "+"}, zeros={"infl": [0]})
    assert model._zero_cells == ((1, 0),)
