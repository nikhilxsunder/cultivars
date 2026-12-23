# filepath: /tests/multivariate/reduced_form/test_error_correction.py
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
"""Tests for the conditional error-correction result: summary and levels form.

A fitted conditional model prints, labels every row of ``beta`` by the
variable or deterministic term it multiplies, and hands a global model a
levels form that reproduces its fitted values in every Johansen case,
including the two that keep a deterministic term inside the cointegrating
space.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from cultivars_engine._core._types import CointegrationTrend

from cultivars.multivariate.reduced_form.closed_global import GVAR
from cultivars.multivariate.reduced_form.error_correction import VECM, VECMX, VECMXResult

_CASES: tuple[CointegrationTrend, ...] = (
    "none",
    "restricted_constant",
    "constant",
    "restricted_trend",
    "trend",
)


def _panel(nobs: int = 300) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Simulate two modelled series cointegrated with one drifting exogenous series.

    Args:
        nobs: Observations.

    Returns:
        The ``(nobs, 2)`` modelled panel and the ``(nobs, 1)`` exogenous one.
    """
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((nobs, 1)), axis=0) + 0.05 * np.arange(nobs)[:, None]
    y = np.column_stack(
        [
            x[:, 0] + rng.standard_normal(nobs) + 3.0,
            0.5 * x[:, 0] + 0.2 * np.cumsum(rng.standard_normal(nobs)),
        ]
    )
    return y, x


def _fit(case: CointegrationTrend, *, order: int = 2, contemporaneous: bool = True) -> VECMXResult:
    """Fit the conditional model on the shared panel.

    Args:
        case: The Johansen case.
        order: Lag order in levels.
        contemporaneous: Whether the exogenous difference enters at time ``t``.

    Returns:
        The fitted result.
    """
    y, x = _panel()
    return VECMX(
        y,
        x,
        order=order,
        rank=1,
        cointegration_trend=case,
        contemporaneous=contemporaneous,
    ).fit()


@pytest.mark.parametrize("contemporaneous", [True, False])
@pytest.mark.parametrize("case", _CASES)
def test_vecmx_summary_renders_in_every_case(
    case: CointegrationTrend, contemporaneous: bool
) -> None:
    """``summary()``, ``str`` and the HTML repr all return text; they used to raise."""
    res = _fit(case, contemporaneous=contemporaneous)
    text = res.summary()
    assert "VECMX(2) Results" in str(text)
    assert "No companion root is reported" in str(text)
    assert str(res)
    assert "VECMX" in res._repr_html_()


@pytest.mark.parametrize("case", _CASES)
def test_vecmx_beta_rows_are_labelled_over_the_joint_vector(case: CointegrationTrend) -> None:
    """Every row of ``beta`` gets one label: modelled, exogenous, then the restricted term."""
    res = _fit(case)
    labels = res._beta_labels()
    restricted: tuple[str, ...] = ()
    if case == "restricted_constant":
        restricted = ("const",)
    elif case == "restricted_trend":
        restricted = ("trend",)
    assert labels == ("y1", "y2", "x1", *restricted)
    assert len(labels) == res.beta.shape[0]
    printed = [row[0] for row in res._summary_table().rows if row[0].startswith("beta[")]
    assert printed == [f"beta[1]: {label}" for label in labels]


def test_vecmx_summary_names_the_exogenous_block() -> None:
    """The metadata carries the count, the names and the timing of the exogenous block."""
    assert dict(_fit("constant")._summary_table().metadata)["Exogenous"] == (
        "1 (x1), contemporaneous"
    )
    lagged = _fit("constant", contemporaneous=False)
    assert dict(lagged._summary_table().metadata)["Exogenous"] == "1 (x1), lagged only"


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("case", _CASES)
def test_vecmx_levels_form_reproduces_the_fitted_values(
    case: CointegrationTrend, order: int
) -> None:
    """Own lags, foreign terms and the deterministic block rebuild the data to rounding.

    The restricted cases were the ones that failed: the term inside ``beta``
    was left out of the deterministic block, so a restricted constant left an
    intercept unexplained and a restricted trend left a slope.
    """
    y, x = _panel()
    res = _fit(case, order=order)
    levels = res.to_varx()
    nobs, p = y.shape[0], order
    rebuilt = x[p:] @ levels.impact.T + res.resid
    for lag in range(p):
        rebuilt = rebuilt + y[p - 1 - lag : nobs - 1 - lag] @ levels.phi[lag].T
        rebuilt = rebuilt + x[p - 1 - lag : nobs - 1 - lag] @ levels.exog_lags[lag].T
    terms = np.column_stack([np.ones(nobs - p), np.arange(p + 1, nobs + 1, dtype=np.float64)])
    width = levels.deterministic.shape[0]
    rebuilt = rebuilt + terms[:, :width] @ levels.deterministic
    np.testing.assert_allclose(rebuilt, y[p:], atol=1e-8)


@pytest.mark.parametrize(
    ("case", "rows"),
    [
        ("none", 0),
        ("restricted_constant", 1),
        ("constant", 1),
        ("restricted_trend", 2),
        ("trend", 2),
    ],
)
def test_vecmx_levels_form_carries_one_row_per_deterministic_term(
    case: CointegrationTrend, rows: int
) -> None:
    """A restricted term counts as a deterministic term of the levels form."""
    assert _fit(case).to_varx().deterministic.shape == (rows, 2)


def test_gvar_reads_the_constant_of_restricted_constant_units() -> None:
    """A global model built from restricted-constant units has a constant, not no trend."""
    rng = np.random.default_rng(0)
    world, satellite = np.zeros(400), np.zeros(400)
    for t in range(1, 400):
        world[t] = world[t - 1] + rng.standard_normal()
        gap = world[t - 1] - satellite[t - 1] + 2.0
        satellite[t] = satellite[t - 1] + 0.3 * gap + 0.5 * rng.standard_normal()
    case: CointegrationTrend = "restricted_constant"
    units = [
        VECMX(world[:, None], satellite[:, None], order=2, rank=1, cointegration_trend=case).fit(),
        VECMX(satellite[:, None], world[:, None], order=2, rank=1, cointegration_trend=case).fit(),
    ]
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    result = GVAR(units, weights, variable_labels=["p", "p"]).solve()
    assert result.trend == "c"


def test_closed_vecm_summary_rows_are_unchanged() -> None:
    """The closed model's table keeps its layout through the shared row builder."""
    rng = np.random.default_rng(0)
    common = np.cumsum(rng.standard_normal(300))
    y = np.column_stack([common, 2 * common + rng.standard_normal(300)])
    table = VECM(y, order=2, rank=1).fit()._summary_table()
    assert [row[0] for row in table.rows[-3:]] == ["y2: ec1", "beta[1]: y1", "beta[1]: y2"]
    assert table.rows[-2][1:3] == ("1.0000", "")
    restricted = VECM(y, order=2, rank=1, cointegration_trend="restricted_constant").fit()
    assert [row[0] for row in restricted._summary_table().rows[-3:]] == [
        "beta[1]: y1",
        "beta[1]: y2",
        "beta[1]: const",
    ]
