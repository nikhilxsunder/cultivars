# filepath: /tests/multivariate/structural/test_set_identification.py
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
"""Tests for the set-identified SVAR summary."""

from __future__ import annotations

import numpy as np

from cultivars.multivariate.reduced_form.vector_autoregression import VAR
from cultivars.multivariate.structural.set_identification import SetIdentifiedSVAR


def test_summary_lists_zero_restrictions() -> None:
    """Name each zero restriction in the metadata, not only in the notes."""
    rng = np.random.default_rng(0)
    res = VAR(rng.standard_normal((121, 3)), order=1, names=("gdp", "infl", "rate")).fit()
    sset = SetIdentifiedSVAR(
        res, {"gdp": "+"}, zeros={"infl": [0], "rate": [0]}, shock="demand"
    ).identify()
    assert sset.zeros == (("infl", 0), ("rate", 0))
    metadata = dict(sset._summary_table().metadata)
    assert metadata["Zero restrictions"] == "infl at lead 0, rate at lead 0"
