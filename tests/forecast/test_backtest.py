# filepath: /tests/forecast/test_backtest.py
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
"""Tests for the public backtest horizon arguments."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from cultivars import exceptions
from cultivars.forecast.backtest import Backtest, BacktestResult


def _forecast_draws(_fitted: object, steps: int, _seed: int | None) -> npt.NDArray[np.float64]:
    """Return three zero-valued draws at each requested horizon."""
    return np.zeros((3, steps, 1))


def _backtest(horizons: int) -> Backtest:
    """Make a deterministic, two-step-ready rolling-origin harness."""
    return Backtest(
        np.arange(8.0), lambda window: window, start=4, horizons=horizons, predict=_forecast_draws
    )


@pytest.mark.parametrize("horizons", [1.5, True, np.bool_(True)])
def test_backtest_rejects_non_integer_horizon_counts(horizons: object) -> None:
    """Reject nonsensical horizon counts before scheduling any fits."""
    with pytest.raises(exceptions.SpecificationError, match="horizons must be an integer"):
        _backtest(cast(int, horizons))


@pytest.mark.parametrize("horizon", [1.5, True, np.bool_(True)])
@pytest.mark.parametrize(
    "select",
    [
        pytest.param(lambda result, horizon: result.losses(horizon=horizon), id="losses"),
        pytest.param(lambda result, horizon: result.quantile(0.5, horizon=horizon), id="quantile"),
        pytest.param(lambda result, horizon: result.record(horizon), id="record"),
    ],
)
def test_result_rejects_non_integer_horizon_selectors(
    select: Callable[[BacktestResult, int], object], horizon: object
) -> None:
    """Apply the same one-based integer rule to all public result selectors."""
    result = _backtest(2).run()

    with pytest.raises(exceptions.SpecificationError, match="horizon must be an integer"):
        select(result, cast(int, horizon))


@pytest.mark.parametrize("horizon", [0, 3])
def test_result_rejects_integer_horizons_outside_the_record(horizon: int) -> None:
    """Keep both endpoints of the allowed range active."""
    result = _backtest(2).run()

    with pytest.raises(exceptions.SpecificationError, match="horizon must"):
        result.record(horizon)


def test_numpy_integer_horizons_preserve_forecast_alignment() -> None:
    """NumPy integer counts and selectors work like the built-in integers."""
    horizon = cast(int, np.int64(2))
    result = _backtest(horizon).run()

    assert result.horizons == 2
    np.testing.assert_array_equal(result.losses(horizon=horizon).ravel(), [25.0, 36.0, 49.0])
