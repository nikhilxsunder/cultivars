# filepath: /tests/multivariate/structural/test_perturbation.py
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
"""Tests for the perturbation DSGE result."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine.exceptions import SpecificationError

from cultivars.multivariate.structural.perturbation import PerturbationDSGE, PerturbationDSGEResult


class _Latent:
    """One AR(1) state, one control equal to it, observed with negligible noise."""

    parameter_names: Sequence[str] = ("rho", "sigma")
    bounds: Sequence[tuple[float, float]] = ((0.0, 0.99), (0.01, 1.0))
    n_states: int = 1
    n_controls: int = 1

    def equations(
        self,
        theta: npt.NDArray[np.float64],
        y_next: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
        x_next: npt.NDArray[np.float64],
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Residuals of the control identity and the AR(1) law of motion."""
        return np.array([y[0] - x[0], x_next[0] - theta[0] * x[0]])

    def steady_state(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The zero steady state."""
        return np.zeros(1), np.zeros(1)

    def shock_loading(self, theta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The innovation scale on the state."""
        return np.array([[theta[1]]])

    def observation(
        self, theta: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The control, observed with negligible noise."""
        return np.array([[0.0, 1.0]]), np.zeros(1), np.array([[1e-4]])

    def log_prior(self, theta: npt.NDArray[np.float64]) -> float:
        """A flat prior."""
        return 0.0


@pytest.fixture(scope="module")
def result() -> PerturbationDSGEResult:
    """An exact first-order fit to a simulated AR(1)."""
    rng = np.random.default_rng(0)
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 0.8 * x[t - 1] + 0.5 * rng.standard_normal()
    return PerturbationDSGE(_Latent(), x, order=1).fit([0.5, 0.3], filter="kalman")


@pytest.mark.parametrize(
    ("horizon", "message"),
    [
        (2.5, "horizon must be an integer; got 2.5."),
        (True, "horizon must be an integer; got True."),
        (0, "horizon must be >= 1; got 0."),
    ],
    ids=["fractional", "boolean", "zero"],
)
def test_impulse_responses_reject_a_horizon_that_is_not_a_positive_integer(
    result: PerturbationDSGEResult, horizon: object, message: str
) -> None:
    """Refuse a fractional or boolean horizon up front, not inside the engine."""
    with pytest.raises(SpecificationError, match=re.escape(message)):
        result.impulse_responses(horizon=horizon)  # type: ignore[arg-type]  # invalid on purpose
