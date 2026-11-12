"""Drop-in replacement for ``alib.strategy_runner.run_strategy`` (same config object, same result dict).

    # before                                          # after
    from alib.strategy_runner import run_strategy     from fastbt import run_strategy
    result = run_strategy(RunConfig(...))             result = run_strategy(RunConfig(...))     # unchanged

``config`` may be the original ``alib.strategy_runner.RunConfig`` or any object with the same attribute names; ``fastbt``
only reads: dat_path, strategy_params, ignore_first_bars, starting_cash, use_lookinsidebar, lookinsidebar_minute_data_dir,
symbol, slippage_xlsx, history_start, output_mode, output_dir.
Nothing from the original ``alib`` package is imported (the slippage workbook reader is a copy in ``fastbt.costs``).
Only the packaged dual-MA strategy and the default engine settings (next-open fills, adaptive open-distance bar path,
reversals allowed) are supported - the same scope as the original distribution's ``run_strategy``.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import backtest
from .costs import cost_for_symbol
from .data import MarketData, load_dat
from .strategy import DualMACross

__all__ = ["run_strategy"]

_STRATEGY = "strategies.DualMACross.generateDualMACrossSignals"


def _resolve_minute_path(config, symbol: str, session: str) -> Path | None:
    d = getattr(config, "lookinsidebar_minute_data_dir", None)
    minute_dir = Path(d) if d is not None else Path(config.dat_path).parent.parent / "1min"
    candidate = minute_dir / f"A_OHLCV_{symbol}_minutes_1_{session}.dat"
    return candidate if candidate.exists() else None


def _cost_per_contract(config, symbol: str) -> float:
    """Cost per contract from ``config.slippage_xlsx`` (0.0 when there is no file, as in the original's zero-cost runs)."""
    xlsx = getattr(config, "slippage_xlsx", None)
    if xlsx is None:
        return 0.0
    resolved = cost_for_symbol(xlsx, symbol)
    if resolved is None:
        warnings.warn(f"No slippage+commission found for symbol={symbol}. Using 0.0 cost_per_contract.", stacklevel=3)
        return 0.0
    return float(max(0.0, resolved))


def run_strategy(config) -> dict:
    fn = getattr(config, "strategy_function", _STRATEGY)
    if fn != _STRATEGY:
        raise ValueError("fastbt supports only the packaged dual-MA strategy.")
    dat_path = Path(config.dat_path)
    m = re.match(r"A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat$", dat_path.name)
    session = m.group(3) if m else "UNKNOWN"
    md = load_dat(dat_path)                                       # daily bars; cached
    symbol = getattr(config, "symbol", None) or md.symbol
    lib = bool(getattr(config, "use_lookinsidebar", False))
    if lib:
        mpath = _resolve_minute_path(config, symbol, session)
        if mpath is not None:
            md = load_dat(dat_path, mpath)                        # + 1-minute bars; cached
    hs = getattr(config, "history_start", None)
    if hs is not None and str(hs).strip():
        keep = md.index >= pd.Timestamp(str(hs))
        if not keep.any():
            raise ValueError(f"No bars remain after history_start={hs} for {dat_path}")
        md = MarketData.from_arrays(md.ts[keep], md.open[keep], md.high[keep], md.low[keep], md.close[keep],
                                    tick_size=md.tick_size, big_point_value=md.big_point_value, symbol=md.symbol,
                                    **({} if not md.has_minute else dict(minute_ts=md.mts, minute_open=md.mopen,
                                                                        minute_high=md.mhigh, minute_low=md.mlow)))
    bpv = getattr(config, "big_point_value", None)
    if bpv is not None and float(bpv) != md.big_point_value:
        md = replace(md, big_point_value=float(bpv))
    res = backtest(md, DualMACross.from_params(dict(getattr(config, "strategy_params", None) or {})),
                   ignore_first_bars=int(max(0, getattr(config, "ignore_first_bars", 300))),
                   cost_per_contract=_cost_per_contract(config, symbol),
                   starting_cash=float(getattr(config, "starting_cash", 0.0)), lookinsidebar=lib)
    out = res.to_dict()
    out["summary"].update({"dat_path": str(dat_path), "symbol_parsed": m.group(1) if m else "UNKNOWN", "session": session,
                           "use_lookinsidebar": lib, "lookinsidebar_minute_dat_found": bool(md.has_minute and lib),
                           "strategy_function": fn, "strategy_params": res.strategy.as_dict()})
    if str(getattr(config, "output_mode", "daily_pnl")).strip().lower() == "full":
        out_dir = Path(getattr(config, "output_dir", "outputs/runs"))
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = re.sub(r"[^A-Za-z0-9]+", "", symbol)
        res.bars.to_csv(out_dir / f"bars_{tag}.csv")
        res.trades.to_csv(out_dir / f"trades_{tag}.csv")
        res.daily_pnl.to_csv(out_dir / f"daily_pnl_{tag}.csv")
    return out
