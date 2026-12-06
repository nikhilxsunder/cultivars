# filepath: /tests/multivariate/reduced_form/test_closed_global.py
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
"""Tests for the closed global VAR diagnostics."""

from __future__ import annotations

import numpy as np

from cultivars.multivariate.reduced_form.closed_global import GVAR
from cultivars.multivariate.reduced_form.error_correction import VECMX


def test_exogeneity_table_reports_a_rank_zero_unit() -> None:
    """The table lists a rank-zero model among the units it cannot test."""
    rng = np.random.default_rng(0)
    world, satellite = np.zeros(400), np.zeros(400)
    for t in range(1, 400):
        world[t] = world[t - 1] + rng.standard_normal()
        gap = world[t - 1] - satellite[t - 1]
        satellite[t] = satellite[t - 1] + 0.3 * gap + 0.5 * rng.standard_normal()

    units = [
        VECMX(world[:, None], satellite[:, None], order=1, rank=0).fit(),
        VECMX(satellite[:, None], world[:, None], order=1, rank=1).fit(),
    ]
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    model = GVAR(units, weights, variable_labels=["p", "p"], unit_names=("world", "satellite"))
    table = model.solve().exogeneity_table()

    assert dict(table.metadata)["Tested"] == "1"
    assert [row[0] for row in table.rows] == ["satellite"]
    assert table.notes[-1] == "Untestable units fitted in levels or at rank zero: ('world',)."
