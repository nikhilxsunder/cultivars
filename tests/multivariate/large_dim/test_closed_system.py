# filepath: /tests/multivariate/large_dim/test_closed_system.py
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
"""Tests for the Bayesian VAR results as closed systems.

A shrunk VAR is the usual source of a connectedness table. Every Bayesian
result exposes the moving-average member the closed-system tools read, at
its posterior-mean coefficients, and is accepted by them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.large_dim.bayesian import BVAR
from cultivars.multivariate.large_dim.gibbs import GibbsBVAR
from cultivars.multivariate.large_dim.hierarchical import HierarchicalBVAR
from cultivars.multivariate.large_dim.spillover import Spillover
from cultivars.multivariate.large_dim.student import StudentBVAR
from cultivars.multivariate.large_dim.volatility import BVARSV
from cultivars.spectral.causality import SpectralCausality
from cultivars.spectral.density import SpectralDensity


def _panel() -> npt.NDArray[np.float64]:
    """Simulate a stable three-variable VAR(1).

    Returns:
        A ``(150, 3)`` panel.
    """
    rng = np.random.default_rng(0)
    y = np.zeros((150, 3))
    for t in range(1, 150):
        y[t] = 0.4 * y[t - 1] + rng.standard_normal(3)
    return y


_FITS: dict[str, Callable[[], object]] = {
    "BVAR": lambda: BVAR(_panel(), order=1).fit(n_draws=20, seed=0),
    "HierarchicalBVAR": lambda: HierarchicalBVAR(_panel(), order=1).fit(
        n_draws=30, n_burn=10, seed=0
    ),
    "GibbsBVAR": lambda: GibbsBVAR(_panel(), order=1).fit(n_draws=30, n_burn=10, seed=0),
    "StudentBVAR": lambda: StudentBVAR(_panel(), order=1).fit(n_draws=30, n_burn=10, seed=0),
    "BVARSV": lambda: BVARSV(_panel(), order=1).fit(n_draws=30, n_burn=10, seed=0),
}


@pytest.mark.parametrize("label", sorted(_FITS))
def test_bayesian_result_is_accepted_as_a_closed_system(label: str) -> None:
    """Each result feeds the spillover table and the model-based spectral views."""
    res = _FITS[label]()
    psi = res.ma_representation(5)  # ty: ignore[unresolved-attribute]
    assert psi.shape == (6, 3, 3)
    np.testing.assert_allclose(psi[0], np.eye(3))
    np.testing.assert_allclose(psi[1], res.coefficients[0])  # ty: ignore[unresolved-attribute]
    Spillover(res)  # ty: ignore[invalid-argument-type]
    SpectralCausality(res)  # ty: ignore[invalid-argument-type]
    SpectralDensity(res)  # ty: ignore[invalid-argument-type]


def test_conjugate_ma_representation_is_that_of_the_posterior_mean_stack() -> None:
    """With one lag the matrices are the powers of the posterior-mean coefficient."""
    res = BVAR(_panel(), order=1).fit(n_draws=20, seed=0)
    psi = res.ma_representation(4)
    lag = res.coefficients[0]
    for lead in range(5):
        np.testing.assert_allclose(psi[lead], np.linalg.matrix_power(lag, lead), atol=1e-12)


@pytest.mark.parametrize(
    ("horizon", "message"),
    [
        (-1, r"horizon must be >= 0; got -1\."),
        (2.5, r"horizon must be an integer; got 2\.5\."),
    ],
)
def test_conjugate_ma_representation_refuses_a_malformed_horizon(
    horizon: int, message: str
) -> None:
    """A negative or fractional horizon is refused by name."""
    res = BVAR(_panel(), order=1).fit(n_draws=20, seed=0)
    with pytest.raises(SpecificationError, match=message):
        res.ma_representation(horizon)


@pytest.mark.parametrize("tool", [SpectralCausality, SpectralDensity])
def test_spectral_refusal_names_every_member_of_the_contract(tool: Callable[..., object]) -> None:
    """The message lists all seven members a source has to expose, not three of them."""
    with pytest.raises(SpecificationError) as raised:
        tool(object())
    for member in (
        "names",
        "nobs",
        "k_endog",
        "coefficients",
        "sigma_u",
        "resid",
        "ma_representation",
    ):
        assert member in str(raised.value)
