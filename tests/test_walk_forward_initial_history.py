import numpy as np
import pandas as pd
import pytest

from alib import walk_forward_fast_parallel_partial_in_sample_potf_sizes_loop as wf


@pytest.mark.parametrize("years_back", [1, 30])
def test_initial_portfolio_preserves_is_history(monkeypatch, years_back):
    index = pd.date_range("2017-01-01", "2020-01-10", freq="B")
    panel = pd.DataFrame({"test_sid": np.arange(len(index)) + 1.0}, index=index)
    pivot = int(index.searchsorted(pd.Timestamp("2020-01-01")))
    start = wf._start_idx_for_years_back(index.values, pivot, years_back)

    def fake_comsha(data, oos_date, portfolio_size):
        assert oos_date == index[pivot - 1]
        return [(None, None, None, data.iloc[:, 0].to_numpy() * p)
                for p in range(1, portfolio_size + 1)]

    monkeypatch.setattr(wf.aportfolio, "comsha", fake_comsha)
    result = wf.run_walk_forward_portfolio_pnls(
        panel, portfolio_sizes=[1, 2], days_wf=len(index),
        oos_date_start="2020-01-01", start_date="2017-01-01",
        is_years_back=years_back, verbose=False,
    )
    for size, actual in result.items():
        expected = panel.iloc[:, 0].to_numpy(dtype=np.float32) * size
        expected[:start] = 0
        np.testing.assert_array_equal(actual.to_numpy(), expected)
        assert actual.iloc[start:pivot].sum() > 0
        np.testing.assert_array_equal(actual.iloc[pivot:], expected[pivot:])
