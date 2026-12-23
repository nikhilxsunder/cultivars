# filepath: /tests/univariate/test_mean_function.py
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
"""Tests for the threshold network's note on a monotone threshold variable."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from cultivars.univariate.mean_function import TARNN


def _notes(threshold_variable: npt.NDArray[np.float64] | None) -> tuple[str, ...]:
    """Summary notes of a small threshold network on white noise."""
    y = np.random.default_rng(0).standard_normal(300)
    fit = TARNN(y, order=1, threshold_variable=threshold_variable).fit()
    return fit._summary_table().notes


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_a_time_trend_threshold_is_named_as_a_single_break(direction: float) -> None:
    """A monotone threshold variable splits the sample once in time, and the summary says so."""
    notes = _notes(direction * np.arange(300.0))
    (note,) = [n for n in notes if "monotone in time" in n]
    assert "single break" in note
    first, second = (150, 149) if direction > 0 else (149, 150)
    assert f"({first} observations, then {second})" in note


def test_an_ordinary_external_variable_gets_no_break_note() -> None:
    """A threshold variable that moves both ways is a recurring regime."""
    notes = _notes(np.random.default_rng(1).standard_normal(300))
    assert any("external" in n for n in notes)
    assert not any("monotone in time" in n for n in notes)


def test_a_self_exciting_fit_gets_no_break_note() -> None:
    """The note belongs to external threshold variables only."""
    assert not any("monotone in time" in n for n in _notes(None))
