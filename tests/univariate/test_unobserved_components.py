# filepath: /tests/univariate/test_unobserved_components.py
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
"""Tests for the component bands and the parameter count of the structural model."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.univariate.unobserved_components import (
    UnobservedComponents,
    UnobservedComponentsResult,
)


def _series(n: int = 200, seed: int = 0) -> npt.NDArray[np.float64]:
    """A local-level series with a little slope."""
    rng = np.random.default_rng(seed)
    slope = np.cumsum(0.01 * rng.standard_normal(n))
    return np.asarray(np.cumsum(slope) + 0.5 * rng.standard_normal(n), dtype=np.float64)


@pytest.fixture(scope="module")
def seasonal_fit() -> UnobservedComponentsResult:
    """A smooth-trend fit with a quarterly seasonal."""
    return UnobservedComponents(_series(), trend="smooth", seasonal=4).fit()


@pytest.mark.parametrize("name", ["level", "slope", "seasonal"])
def test_every_present_component_has_a_band(
    seasonal_fit: UnobservedComponentsResult, name: str
) -> None:
    """Each component the specification carries exposes a positive band of its length."""
    path = getattr(seasonal_fit, name)
    std = getattr(seasonal_fit, f"{name}_std")
    assert std.shape == path.shape
    assert np.all(np.isfinite(std))
    assert np.all(std >= 0.0)
    assert float(std.max()) > 0.0


def test_band_properties_match_the_private_computation(
    seasonal_fit: UnobservedComponentsResult,
) -> None:
    """The public bands are the paths ``_component_std`` already computed."""
    for name in ("level", "slope", "seasonal"):
        np.testing.assert_array_equal(
            getattr(seasonal_fit, f"{name}_std"), seasonal_fit._component_std(name)
        )


@pytest.mark.parametrize("name", ["slope", "cycle", "seasonal"])
def test_a_missing_component_band_is_refused_by_name(name: str) -> None:
    """A band for an absent component raises the package error, not ``KeyError``."""
    result = UnobservedComponents(_series(), trend="level").fit()
    with pytest.raises(SpecificationError, match=f"no {name} component"):
        getattr(result, f"{name}_std")
    with pytest.raises(SpecificationError, match=f"no {name} component"):
        result._component_std(name)


def test_n_params_is_an_integer(seasonal_fit: UnobservedComponentsResult) -> None:
    """The parameter count is an ``int``, as on the other univariate results."""
    assert type(seasonal_fit.n_params) is int
    assert dict(seasonal_fit._summary_table().metadata)["Parameters"] == str(seasonal_fit.n_params)
