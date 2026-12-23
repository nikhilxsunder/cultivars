# filepath: /tests/univariate/test_threshold.py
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
"""Tests that the threshold fronts take their search defaults from the engine."""

from __future__ import annotations

import inspect

import pytest
from cultivars_engine._core._defaults import _DEFAULT_GRID, _DEFAULT_TRIM

from cultivars.univariate.threshold import SETAR, TAR


@pytest.mark.parametrize("model", [SETAR, TAR])
def test_search_defaults_are_the_engine_constants(model: type[SETAR] | type[TAR]) -> None:
    """``trim`` and ``n_grid`` default to the shared constants, not to copies of them."""
    parameters = inspect.signature(model.__init__).parameters
    assert parameters["trim"].default is _DEFAULT_TRIM
    assert parameters["n_grid"].default is _DEFAULT_GRID
