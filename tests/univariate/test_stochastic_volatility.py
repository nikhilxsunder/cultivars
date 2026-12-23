# filepath: /tests/univariate/test_stochastic_volatility.py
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
"""Tests that the stochastic-volatility models keep the slotted layout of their bases."""

from __future__ import annotations

import numpy as np
import pytest

from cultivars.univariate.stochastic_volatility import SV, UCSV


@pytest.mark.parametrize("model", [SV, UCSV])
def test_model_instances_have_no_dict(model: type[SV] | type[UCSV]) -> None:
    """An instance carries no ``__dict__``, so a misspelt attribute cannot be set."""
    instance = model(np.random.default_rng(0).standard_normal(200))
    assert not hasattr(instance, "__dict__")
    with pytest.raises(AttributeError):
        instance.not_an_attribute = 1  # ty: ignore[unresolved-attribute]
