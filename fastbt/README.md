# fastbt

A numba-compiled, DataFrame-free backtester for the packaged **dual-MA cross** strategy. It reproduces the original pandas path
(`strategies/DualMACross.py` + `alib/execution_engine_lookinsidebar.py`) **bit for bit**, in a fraction of the time.

**Self-contained:** the package needs only numpy, pandas and numba. It imports nothing from the original bundle (`alib`, `strategies`, `read_ts`);
copy the `fastbt/` folder anywhere and it works. (`tests/test_fastbt.py` checks this statically and by running a copy of the folder alone.)

```python
import fastbt as fb

md  = fb.load_symbol("@ES", data_dir="data")            # numpy arrays, loaded once (daily + 1-minute look-inside data)
res = fb.backtest(md, fb.DualMACross(fast_period=20, slow_period=40, atr_period=14, s=0.4, x=0.4, dir=2))

res.summary      # dict, same keys as run_strategy()["summary"] (+ sharpe, max_drawdown)
res.trades       # DataFrame: side, qty, price, commission, reason, position_after
res.bars         # DataFrame: open/high/low/close, position, cash, equity, bar_pnl
res.daily_pnl    # Series
res.signals      # DataFrame: entry_side, qty, exit_signal, stop_value, target_value, ...
res.indicators   # fast_ma, slow_ma, atr (for plotting)
```

The frames are built lazily, only when you access them; `fb.backtest(...)` itself is the compiled run (about 0.5 ms on @ES).

## Replace the original call

```python
from alib.strategy_runner import run_strategy      # before
from fastbt import run_strategy                    # after: same RunConfig, same result dict
```

`fastbt.run_strategy(config)` reads the original `RunConfig` (any object with the same attributes works; `alib` itself is not needed) and returns
`{"summary", "daily_pnl", "trades", "bars", "signals"}`. `bars` carries the accounting columns (OHLC, position, cash, equity, bar_pnl),
not the original's order-state columns.

## Parameter sweeps

```python
grid = fb.param_grid(fast_period=range(3, 41), slow_period=range(20, 251, 5), atr_period=[14], s=[0, 1, 2, 3], x=[0, 2, 4], dir=[2])
table = fb.sweep(md.slice(end="2020-01-01"), grid)       # one compiled call, one row per strategy
table.sort_values("sharpe", ascending=False).head()
```

`sweep` accepts a DataFrame / dict / `(N, 9)` array / list of `DualMACross`, and returns the parameters plus
`fills, final_position, ending_equity, net_pnl, ambiguous, resolved_with_minute, sharpe, max_drawdown, digest`
(`digest` is a checksum of every fill, handy for exact comparisons between implementations).
About 0.3 ms per strategy on @ES (20,000 strategies in roughly 7 s, one thread).

## Data

* `fb.load_dat(daily_path, minute_path=None)` / `fb.load_symbol("@ES", data_dir)` read the project's `A_OHLCV_*.dat` files with numpy only.
* `fb.MarketData.from_dataframe(ohlc, tick_size=..., big_point_value=..., minute=minute_df)` for your own data (DatetimeIndex, open/high/low/close).
* `md.slice(start, end)` cuts a period (daily + minute bars; look-inside windows unchanged), e.g. for an in-sample / out-of-sample split.
* `md.without_minute()` / `lookinsidebar=False` switch the look-inside logic off.

Options of `backtest` / `sweep`: `ignore_first_bars=300`, `cost_per_contract=0.0`, `starting_cash=0.0`, `lookinsidebar=True`.

## Costs

`cost_per_contract` is a plain number. To take it from a slippage workbook like the original does: `fb.cost_for_symbol("data/slippage.xlsx", "@ES")`
(`fb.load_slippage_by_symbol` / `fb.resolve_cost_per_contract` are the underlying functions, copied from `alib/execution_engine.py` and tested to
return the same results; symbol matching ignores case and a leading `@`). `fastbt.run_strategy` uses it when `config.slippage_xlsx` is set, and warns
and uses 0.0 if the symbol is missing. The reader needs a workbook saved by Excel (text as shared strings); like the original's reader it returns
nothing for files whose text is stored inline (e.g. written by openpyxl 3.1+), i.e. zero cost.

## What is guaranteed (and tested)

`tests/test_fastbt.py` compares against the original implementation with `check_exact=True` (no tolerance) on

* trades, bars (position / cash / equity / bar PnL), daily PnL and signals, for every direction (`dir` 0 / 1 / 2), with and without stop /
  target, fixed and risk-based sizing, look-inside on and off, zero and non-zero cost per contract, a non-zero starting cash;
* synthetic data (no data files needed) and the real @ES / @CL files, including the drop-in `run_strategy`;
* sweeps: every metric equals the single run's and the original engine's. `net_pnl`, `fills`, `max_drawdown` and the ambiguous-bar counts are exact;
  `sharpe` is accumulated online in the kernel and agrees with the pandas Sharpe to floating-point rounding (about 1e-16 relative).

```
python -m pytest tests/test_fastbt.py
```

## Limits

* One strategy (the dual-MA cross) and the engine's default behaviour: next-open fills, adaptive open-distance bar path, reversals allowed.
  It is not a general order-type engine. Another strategy would need its own signal step in `kernels.py`.
* Daily PnL is summed per calendar day; with several bars per day the float summation order may differ from pandas' `groupby` in the last bits
  (daily bars are exact).
* `sweep` metrics (`sharpe`, `max_drawdown`) are computed over the whole data passed in; split with `md.slice(...)` for in-sample / out-of-sample.
* Single-threaded. A process pool over parameter chunks scales it out if needed.

## numba notes

* Needs `numba` (`pip install numba`, see `requirements.txt` here). The first call on a machine compiles the kernels (roughly 20 s); numba caches
  them on disk afterwards (`__pycache__`). `fb.warmup()` triggers it explicitly so it stays out of your timings.
* `NUMBA_DISABLE_JIT=1` runs the same functions as plain Python (very slow, useful for debugging).

## Layout

```
fastbt/
  data.py       MarketData, .dat reader (numpy only), slice()
  strategy.py   DualMACross parameters + validation (same checks and messages as the original)
  kernels.py    numba kernels: rolling mean (pandas' Kahan arithmetic), sparse event-driven engine, bar accounting, dense signals
  backtest.py   backtest(), sweep(), param_grid(), warmup(), BacktestResult
  costs.py      slippage.xlsx reader (standard library only) + symbol -> cost lookup
  compat.py     run_strategy(config) drop-in
```

Demo with charts and timings: `notebooks/fastbt_vs_dataframes_demo.ipynb`.
