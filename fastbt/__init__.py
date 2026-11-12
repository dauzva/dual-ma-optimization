"""fastbt - a numba-compiled, DataFrame-free backtester for the dual-MA cross strategy.

    import fastbt as fb

    md  = fb.load_symbol("@ES", data_dir="data")                      # or fb.load_dat(daily_path, minute_path)
    res = fb.backtest(md, fb.DualMACross(fast_period=20, slow_period=60, s=2.0, x=3.0))
    res.summary, res.trades, res.bars, res.daily_pnl, res.signals      # same layout as the DataFrame engine
    tbl = fb.sweep(md, fb.param_grid(fast_period=range(5, 41, 5), slow_period=range(50, 201, 10)))   # one row per strategy

    from fastbt import run_strategy                                     # drop-in for alib.strategy_runner.run_strategy

Results are bit-identical to the original pandas implementation (see tests/test_fastbt.py); it is just much faster.
"""
from .backtest import BacktestResult, backtest, param_grid, sweep, warmup
from .compat import run_strategy
from .costs import cost_for_symbol, load_slippage_by_symbol, resolve_cost_per_contract
from .data import MarketData, find_dat_files, load_dat, load_symbol, read_dat
from .strategy import DualMACross

__all__ = ["backtest", "sweep", "param_grid", "warmup", "BacktestResult", "DualMACross", "MarketData", "load_dat",
           "load_symbol", "find_dat_files", "read_dat", "run_strategy", "cost_for_symbol", "load_slippage_by_symbol",
           "resolve_cost_per_contract"]
__version__ = "0.1.0"
