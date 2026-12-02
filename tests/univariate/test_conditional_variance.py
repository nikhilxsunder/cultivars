# filepath: /tests/univariate/test_conditional_variance.py
#
# Copyright (c) 2026 Nikhil Sunder and John Bernardin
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
"""Tests for conditional-variance summary rendering."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from cultivars.univariate.conditional_variance import ARMAGARCH, ARMAGARCHResult


def _variance_note(result: ARMAGARCHResult) -> str:
    """Return the summary note that reports variance persistence."""
    return next(note for note in result._summary_table().notes if note.startswith("Variance:"))


@pytest.fixture
def arma_garch_result() -> ARMAGARCHResult:
    """A short AR-GARCH fit with a usable finite half-life."""
    rng = np.random.default_rng(0)
    return ARMAGARCH(rng.standard_normal(500), ar_lags=1, ma_lags=0).fit()


def test_summary_table_reports_finite_half_life(arma_garch_result: ARMAGARCHResult) -> None:
    """Finite half-life values are included in the variance note."""
    assert math.isfinite(arma_garch_result.half_life)
    note = _variance_note(arma_garch_result)
    assert f"half-life {arma_garch_result.half_life:.2f} periods." in note


@pytest.mark.parametrize("bad_half_life", [float("inf"), float("nan"), float("-inf")])
def test_summary_table_omits_non_finite_half_life(
    arma_garch_result: ARMAGARCHResult, bad_half_life: float
) -> None:
    """Non-finite half-life values are omitted instead of printed literally."""
    with patch.object(ARMAGARCHResult, "half_life", bad_half_life):
        note = _variance_note(arma_garch_result)
    assert note.endswith(".")
    assert "half-life" not in note
    assert "inf" not in note.lower()
    assert "nan" not in note.lower()
