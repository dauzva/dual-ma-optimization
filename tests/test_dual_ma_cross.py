from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alib.execution_engine import (
    EngineConfig, run_signal_engine, _round_price_to_tick, _round_price_to_tick_directional,
)
from alib.execution_engine_lookinsidebar import LookInsideBarConfig, run_signal_engine_lookinsidebar
from strategies.DualMACross import generateDualMACrossSignals


def _bars(closes=(103, 102, 101, 104, 105, 106, 107, 108, 109)):
    close = np.asarray(closes, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close) + 1,
         "low": np.minimum(open_, close) - 1, "close": close},
        index=pd.date_range("2021-01-01", periods=len(close), freq="D"),
    )


def _signals(bars, **overrides):
    params = dict(fast_period=1, slow_period=2, atr_period=2, s=1, x=1, poz=1, dir=1)
    params.update(overrides)
    return generateDualMACrossSignals(bars, **params)


def _run(bars, signals, *, engine="minute", minutes=None):
    cfg = EngineConfig(symbol="@TEST", big_point_value=1, tick_size=0.25,
                       cost_per_contract=0, ignore_first_bars=0, bar_path="O-L-H-C")
    if engine == "bar":
        return run_signal_engine(ohlc=bars, signals=signals, config=cfg)
    return run_signal_engine_lookinsidebar(
        ohlc=bars, signals=signals, config=cfg,
        lookinsidebar=LookInsideBarConfig(enabled=minutes is not None, minute_ohlc=minutes),
    )


@pytest.mark.parametrize("engine", ["bar", "minute"])
@pytest.mark.parametrize("direction", [0, 1, 2])
def test_crosses_enter_next_open_and_exit_or_reverse(engine, direction):
    bars = _bars((103, 102, 101, 104, 105, 106, 100, 99, 104, 105))
    result = _run(bars, _signals(bars, dir=direction, s=100, x=100), engine=engine)
    fills = result.trades
    if direction == 1:
        assert fills["reason"].tolist() == ["ENTRY", "EXIT_SIGNAL", "ENTRY"]
        assert fills.index.tolist() == [bars.index[4], bars.index[7], bars.index[9]]
    elif direction == 0:
        assert fills["reason"].tolist() == ["ENTRY", "EXIT_SIGNAL"]
        assert fills.index.tolist() == [bars.index[7], bars.index[9]]
    else:
        assert fills["reason"].tolist() == ["ENTRY", "EXIT_REV", "ENTRY_REV", "EXIT_REV", "ENTRY_REV"]
        assert fills.index.tolist() == [bars.index[4], bars.index[7], bars.index[7], bars.index[9], bars.index[9]]
    assert fills["price"].tolist() == bars.loc[fills.index, "open"].tolist()


@pytest.mark.parametrize("engine", ["bar", "minute"])
@pytest.mark.parametrize("reason", ["STOP", "TARGET"])
@pytest.mark.parametrize("short", [False, True])
def test_brackets_persist_until_hit_and_do_not_reenter_without_cross(engine, reason, short):
    bars = _bars()
    if reason == "STOP":
        bars.loc[bars.index[6], "low"] = 99.0
    else:
        bars.loc[bars.index[6], "high"] = 117.0
    if short:
        bars = pd.DataFrame({"open": 200 - bars.open, "high": 200 - bars.low,
                             "low": 200 - bars.high, "close": 200 - bars.close})
    signals = _signals(bars, dir=0 if short else 1, s=1 if reason == "STOP" else 3, x=3)
    result = _run(bars, signals, engine=engine)
    assert result.trades["reason"].tolist() == ["ENTRY", reason]
    assert result.trades.index.tolist() == [bars.index[4], bars.index[6]]
    expected_long = 100.0 if reason == "STOP" else 116.0
    assert result.trades.iloc[-1]["price"] == (200 - expected_long if short else expected_long)
    assert signals.loc[bars.index[4]:, "stop_value"].nunique() == 1
    assert signals.loc[bars.index[4]:, "target_value"].nunique() == 1


@pytest.mark.parametrize("first", ["STOP", "TARGET"])
@pytest.mark.parametrize("entry_bar", [False, True])
def test_one_minute_sequence_resolves_both_hits_in_exact_bar_window(first, entry_bar):
    bars = _bars().iloc[:6].copy()
    i = 4 if entry_bar else 5
    bars.loc[bars.index[i], ["high", "low"]] = [110.0, 98.0]
    start, end = bars.index[i - 1], bars.index[i]
    target_first = (104.0, 109.0, 103.0, 108.0)
    stop_first = (104.0, 105.0, 99.0, 100.0)
    early, late = (target_first, stop_first) if first == "TARGET" else (stop_first, target_first)
    # The opposite hit at the previous daily close must be excluded. The
    # final timestamp belongs to this bar and must be included.
    minutes = pd.DataFrame([late, early, late], columns=["open", "high", "low", "close"],
                           index=[start, start + pd.Timedelta(minutes=1), end])
    signals = _signals(bars)
    result = _run(bars, signals, minutes=minutes)
    assert result.trades["reason"].tolist() == ["ENTRY", first]
    assert result.trades.iloc[-1]["price"] == (100.0 if first == "STOP" else 108.0)
    assert result.summary["lookinsidebar_resolved_with_minute"] == 1
    if first == "TARGET":
        assert _run(bars, signals, engine="bar").trades.iloc[-1]["reason"] == "STOP"


def test_warmup_and_equal_averages_do_not_create_false_crosses():
    bars = _bars((100, 101, 102, 102, 103, 104))
    assert not _signals(bars, dir=2)["entry_side"].any()
    bars = _bars((103, 102, 101, 104, 104, 105, 105, 106))
    signals = _signals(bars, dir=2)
    assert signals.loc[signals.entry_side != 0, "entry_side"].tolist() == [1]
    assert not signals["exit_signal"].any()


def test_risk_is_frozen_at_signal_and_new_cross_cannot_change_old_intrabar_risk():
    bars = _bars((103, 102, 101, 104, 105, 106, 100, 99))
    signals = _signals(bars, dir=2)
    # Bullish signal at index 3; next open 104, signal ATR 4 => 100 / 108.
    assert signals.iloc[4].stop_value == 100
    assert signals.iloc[4].target_value == 108
    assert signals.iloc[6].stop_value == 100
    assert signals.iloc[6].target_value == 108
    # Reverse at open 100 using index-6 ATR (3 + 8) / 2, not index-7 ATR.
    assert signals.iloc[7].stop_value == 105.5
    assert signals.iloc[7].target_value == 94.5
    changed = bars.copy()
    changed.loc[changed.index[4], ["high", "low", "close"]] = [150, 90, 140]
    changed_signals = _signals(changed, dir=2)
    assert changed_signals.iloc[4].stop_value == signals.iloc[4].stop_value
    assert changed_signals.iloc[4].target_value == signals.iloc[4].target_value


@pytest.mark.parametrize("engine", ["bar", "minute"])
def test_raw_stop_trigger_is_checked_before_global_floor_tick_fill(engine):
    bars = _bars().iloc[:7].copy()
    # Raw stop = 104 - 4*0.33 = 102.68. 102.70 must not trigger it;
    # 102.60 must trigger even though the floor-aligned fill is 102.50.
    bars.loc[bars.index[5], "low"] = 102.70
    bars.loc[bars.index[6], "low"] = 102.60
    result = _run(bars, _signals(bars, s=0.33, x=100), engine=engine)
    assert result.trades["reason"].tolist() == ["ENTRY", "STOP"]
    assert result.trades.index[-1] == bars.index[6]
    assert result.trades.iloc[-1]["price"] == 102.50


def test_signals_are_prefix_causal():
    bars = _bars((103, 102, 101, 104, 105, 106, 100, 99, 104, 105))
    full = _signals(bars, dir=2)
    for end in range(1, len(bars) + 1):
        pd.testing.assert_frame_equal(_signals(bars.iloc[:end], dir=2), full.iloc[:end])


@pytest.mark.parametrize("price,tick,expected", [
    (102.68, 0.25, 102.5), (-1.12, 0.25, -1.25),
    (0.3, 0.1, 0.3), (10.07, 0.1, 10.0), (100.5, 0.25, 100.5),
])
def test_global_tick_floor_is_side_independent_and_idempotent(price, tick, expected):
    rounded = _round_price_to_tick(price, tick)
    assert rounded == pytest.approx(expected)
    assert _round_price_to_tick(rounded, tick) == rounded
    for side in (-1, 1):
        assert _round_price_to_tick_directional(price, tick, side=side) == rounded


@pytest.mark.parametrize("params", [
    {"fast_period": 2, "slow_period": 2}, {"atr_period": 0},
    {"fast_period": 1.5}, {"s": -1}, {"x": np.nan}, {"dir": 3},
])
def test_invalid_parameters_are_rejected(params):
    with pytest.raises(ValueError):
        _signals(_bars(), **params)


def test_optimizer_registration_and_dir_split_parameters():
    import optimize_all_symbols
    import optimize_single_symbol
    import run_all_symbols_optimization_dir_split as runner

    args = argparse.Namespace(strategy="dual_ma_cross")
    expected = "strategies.DualMACross.generateDualMACrossSignals"
    assert optimize_all_symbols._resolve_strategy_function(args) == expected
    assert optimize_single_symbol._resolve_strategy_function(args) == expected
    assert runner.STRATEGY == "dual_ma_cross"
    assert runner.USE_LOOKINSIDEBAR
    assert runner.LOOKINSIDEBAR_MINUTE_DATA_DIR == "data/1min"
    for direction in runner.DIR_VALUES:
        for bound in ("lower", "upper"):
            params = dict(runner.BASE_PARAMS)
            params.update({spec["name"]: spec[bound] for spec in runner.PARAM_SPECS})
            params["dir"] = direction
            generateDualMACrossSignals(_bars(), **params)
