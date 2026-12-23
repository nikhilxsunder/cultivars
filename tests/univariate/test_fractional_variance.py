# filepath: /tests/univariate/test_fractional_variance.py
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
"""Tests for the fractionally integrated variance fronts: defaults, notes and params."""

from __future__ import annotations

import inspect

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine._core._defaults import _DEFAULT_TRUNCATION

from cultivars.univariate.conditional_variance import (
    ARMAFIGARCH,
    ARMAGARCH,
    FIGARCH,
    GARCH,
    _truncation_note,
)


def _returns(n: int, seed: int = 0) -> npt.NDArray[np.float64]:
    """A GARCH(1, 1) series."""
    rng = np.random.default_rng(seed)
    y, variance = np.zeros(n), 1.0
    for t in range(1, n):
        variance = 0.1 + 0.1 * y[t - 1] ** 2 + 0.8 * variance
        y[t] = np.sqrt(variance) * rng.standard_normal()
    return y


@pytest.mark.parametrize("model", [FIGARCH, ARMAFIGARCH])
def test_truncation_defaults_to_the_engine_constant(
    model: type[FIGARCH] | type[ARMAFIGARCH],
) -> None:
    """Both fronts read one default, so they cannot drift apart."""
    assert inspect.signature(model.__init__).parameters["truncation"].default is (
        _DEFAULT_TRUNCATION
    )


def test_truncation_note_only_when_the_window_exceeds_the_sample() -> None:
    """The note appears exactly when weights reach before the first observation."""
    assert _truncation_note(1000, 1000) is None
    assert _truncation_note(1000, 5000) is None
    note = _truncation_note(1000, 600)
    assert note is not None
    assert "1000 retained weights" in note
    assert "600 observations" in note


@pytest.mark.parametrize("truncation, flagged", [(1000, True), (200, False)])
def test_figarch_summary_flags_a_window_longer_than_the_sample(
    truncation: int, flagged: bool
) -> None:
    """A 500-observation fit under the default window says its tail is backcast."""
    y = _returns(500)
    for fit in (
        FIGARCH(y, truncation=truncation).fit(),
        ARMAFIGARCH(y, ar_lags=1, truncation=truncation).fit(),
    ):
        notes = fit._summary_table().notes
        assert any("retained weights outnumber" in n for n in notes) is flagged
        assert notes[-1].startswith("Standard errors")


def test_params_hold_builtin_floats_only() -> None:
    """Every entry of ``params`` is a ``float``, scalars and array entries alike."""
    y = _returns(500)
    fits = (
        GARCH(y).fit(),
        ARMAGARCH(y, ar_lags=1, ma_lags=1).fit(),
        FIGARCH(y, truncation=200).fit(),
        ARMAFIGARCH(y, ar_lags=1, truncation=200).fit(),
    )
    for fit in fits:
        assert fit.params
        assert all(type(value) is float for value in fit.params.values()), type(fit).__name__
