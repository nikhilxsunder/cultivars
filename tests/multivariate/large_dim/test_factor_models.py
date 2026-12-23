# filepath: /tests/multivariate/large_dim/test_factor_models.py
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
"""Tests for the construction checks of the two factor models.

A malformed specification is refused when the model is built, in the same
words and with the same error class in both models, and not when the
factor VAR is assembled inside ``fit``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.large_dim.dynamic_factor import DFM
from cultivars.multivariate.large_dim.factor_augmented import FAVAR


def _panel() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Simulate a twelve-series panel with two factors and one observed series.

    Returns:
        The ``(200, 12)`` panel and the ``(200, 1)`` observed block.
    """
    rng = np.random.default_rng(0)
    factors = 0.1 * np.cumsum(rng.standard_normal((200, 2)), axis=0)
    panel = factors @ rng.standard_normal((2, 12)) + rng.standard_normal((200, 12))
    return panel, rng.standard_normal((200, 1))


def _dfm(order: int) -> object:
    """Build a dynamic factor model of the given order."""
    return DFM(_panel()[0], order=order, n_factors=2)


def _favar(order: int) -> object:
    """Build a factor-augmented VAR of the given order."""
    panel, observed = _panel()
    return FAVAR(panel, observed, n_factors=2, order=order)


@pytest.mark.parametrize("build", [_dfm, _favar])
@pytest.mark.parametrize(
    ("order", "message"),
    [
        (-1, r"order must be >= 0; got -1\."),
        (1.5, r"order must be an integer; got 1\.5\."),
        (True, r"order must be an integer; got True\."),
    ],
)
def test_factor_model_refuses_a_malformed_order_at_construction(
    build: Callable[[int], object], order: int, message: str
) -> None:
    """A negative order failed only at ``fit``; a fractional or boolean one was truncated."""
    with pytest.raises(SpecificationError, match=message):
        build(order)


@pytest.mark.parametrize("build", [_dfm, _favar])
@pytest.mark.parametrize("order", [0, 1, 2])
def test_factor_model_accepts_a_non_negative_integer_order(
    build: Callable[[int], object], order: int
) -> None:
    """Order zero, the static case, stays available."""
    assert build(order) is not None


def test_favar_refuses_an_unknown_trend_at_construction() -> None:
    """The trend choice is checked with the rest of the specification."""
    panel, observed = _panel()
    with pytest.raises(SpecificationError, match="trend must be one of"):
        FAVAR(panel, observed, n_factors=2, order=1, trend="zz")  # ty: ignore[invalid-argument-type]


def test_too_many_factors_is_the_same_error_in_both_models() -> None:
    """Both models call an impossible factor count a malformed specification."""
    panel, observed = _panel()
    message = r"n_factors \(13\) exceeds what a \(200, 12\) panel can support"
    with pytest.raises(SpecificationError, match=message):
        DFM(panel, order=1, n_factors=13)
    with pytest.raises(SpecificationError, match=message):
        FAVAR(panel, observed, n_factors=13, order=1)
