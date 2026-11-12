"""Public API: ``backtest`` (one strategy, full results) and ``sweep`` (many strategies, one metrics row each)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from . import kernels as K
from .data import MarketData
from .strategy import PARAM_COLUMNS, DualMACross, validate_params

__all__ = ["backtest", "sweep", "param_grid", "warmup", "BacktestResult"]

_NS_PER_DAY = 86_400_000_000_000
_DEFAULTS = DualMACross().as_dict()


def _kernel_args(md: MarketData, ignore_first_bars: int, cost_per_contract: float, starting_cash: float, lookinsidebar: bool):
    has_min = bool(lookinsidebar) and md.has_minute
    return (md.close, md.tr, md.open, md.high, md.low, md.win_start, md.win_end, md.mopen, md.mhigh, md.mlow,
            has_min, float(md.tick_size), float(md.big_point_value), int(ignore_first_bars), float(cost_per_contract),
            float(starting_cash))


# ------------------------------------------------------------------------------------------------ single run
class BacktestResult:
    """Everything the DataFrame engine returns, built lazily from the compiled run's fill list.

    ``summary`` (dict), ``trades`` (DataFrame), ``bars`` (DataFrame: position/cash/equity/bar_pnl), ``daily_pnl`` (Series)
    and ``signals`` (DataFrame) have the same layout and the same values as ``alib.strategy_runner.run_strategy``'s
    result; they are only materialised when first accessed.  ``record`` holds the raw numbers.
    """

    def __init__(self, md, strategy, options, record, n_fills, tb, tside, tq, tp, trs):
        self.market, self.strategy, self.options = md, strategy, options
        self.record = record
        self.n_fills = n_fills
        self._fills = (tb[:n_fills].copy(), tside[:n_fills].copy(), tq[:n_fills].copy(), tp[:n_fills].copy(), trs[:n_fills].copy())

    # ---- raw numbers
    @property
    def sharpe(self) -> float:
        """Annualised (sqrt(252)) Sharpe of the bar PnL; equals the DataFrame code's daily Sharpe for daily bars."""
        return float(self.record[K.COL_SHARPE])

    @property
    def max_drawdown(self) -> float:
        return float(self.record[K.COL_MAXDD])

    @cached_property
    def _accounting(self):
        tb, tside, tq, tp, _ = self._fills
        o = self.options
        return K.bars_from_fills(self.market.n, self.n_fills, tb, tside, tq, tp, self.market.close, self.market.big_point_value,
                                 o["cost_per_contract"], o["starting_cash"])

    # ---- frames
    @cached_property
    def trades(self) -> pd.DataFrame:
        tb, tside, tq, tp, trs = self._fills
        if self.n_fills == 0:
            return pd.DataFrame(columns=["side", "qty", "price", "commission", "reason", "position_after"])
        _, _, _, _, pos_after, comm = self._accounting
        idx = self.market.datetimes(self.market.ts[tb])
        return pd.DataFrame({
            "side": ["BUY" if s > 0 else "SELL" for s in tside], "qty": tq, "price": tp, "commission": comm,
            "reason": [K.REASON_NAMES[r] for r in trs], "position_after": pos_after}, index=idx)

    @cached_property
    def bars(self) -> pd.DataFrame:
        pos, cash, eq, bp, _, _ = self._accounting
        m = self.market
        return pd.DataFrame({"open": m.open, "high": m.high, "low": m.low, "close": m.close,
                             "position": pos, "cash": cash, "equity": eq, "bar_pnl": bp}, index=m.index)

    @cached_property
    def daily_pnl(self) -> pd.Series:
        bp = self._accounting[3]
        day = self.market.ts - self.market.ts % _NS_PER_DAY
        starts = np.concatenate(([0], np.flatnonzero(day[1:] != day[:-1]) + 1))
        sums = np.add.reduceat(bp, starts)
        return pd.Series(sums, index=self.market.datetimes(day[starts]), name="daily_pnl")

    @cached_property
    def signals(self) -> pd.DataFrame:
        """The strategy's signal frame (entry_side, qty, exit_signal, stop/target levels), as ``generateDualMACrossSignals`` returns it."""
        entry, qty, exitsig, stop, tgt, *_ = self._dense_signals
        p = self.strategy
        return pd.DataFrame({
            "entry_side": entry, "entry_type": "mkt_next_open", "qty": qty, "exit_signal": exitsig, "exit_type": "mkt_next_open",
            "stop_type": "price" if p.s > 0 else "none", "stop_value": stop,
            "target_type": "price" if p.x > 0 else "none", "target_value": tgt}, index=self.market.index.rename("datetime"))

    @cached_property
    def indicators(self) -> pd.DataFrame:
        """Fast MA, slow MA and ATR used by the strategy (handy for plotting)."""
        *_, fma, sma, atr = self._dense_signals
        return pd.DataFrame({"fast_ma": fma, "slow_ma": sma, "atr": atr}, index=self.market.index.rename("datetime"))

    @cached_property
    def _dense_signals(self):
        m, p = self.market, self.strategy
        return K.dual_ma_signals(m.close, m.open, m.tr, int(p.dir), int(p.fast_period), int(p.slow_period), int(p.atr_period),
                                 float(p.s), float(p.x), int(p.poz), int(p.qty_atr_period), float(p.risk_dollars),
                                 float(m.big_point_value))

    @cached_property
    def summary(self) -> dict:
        r, o = self.record, self.options
        end_eq = float(self.bars["equity"].iloc[-1])
        return {
            "symbol": self.market.symbol, "bars": float(self.market.n), "fills": float(self.n_fills),
            "final_position": float(r[K.COL_POSITION]), "net_pnl": float(end_eq - o["starting_cash"]),
            "total_commission": float(self.trades["commission"].sum()) if self.n_fills else 0.0,
            "ending_equity": end_eq, "cost_per_contract": float(o["cost_per_contract"]),
            "bar_path": "ADAPTIVE_OPEN_DISTANCE", "ignore_first_bars": float(o["ignore_first_bars"]),
            "lookinsidebar_enabled": "1" if o["lookinsidebar"] else "0",
            "lookinsidebar_ambiguous_bars": float(r[K.COL_AMBIGUOUS]),
            "lookinsidebar_resolved_with_minute": float(r[K.COL_RESOLVED]),
            "sharpe": self.sharpe, "max_drawdown": self.max_drawdown,
        }

    def to_dict(self) -> dict:
        """Same keys as ``alib.strategy_runner.run_strategy``'s return value."""
        return {"summary": self.summary, "daily_pnl": self.daily_pnl, "trades": self.trades, "bars": self.bars,
                "signals": self.signals}

    def __repr__(self) -> str:
        s = self.summary
        return (f"BacktestResult({self.market.symbol}, fills={int(s['fills'])}, net_pnl={s['net_pnl']:,.2f}, "
                f"sharpe={s['sharpe']:.3f}, max_dd={s['max_drawdown']:,.0f})")


def backtest(market: MarketData, strategy: DualMACross | None = None, *, ignore_first_bars: int = 300,
             cost_per_contract: float = 0.0, starting_cash: float = 0.0, lookinsidebar: bool = True) -> BacktestResult:
    """Run one strategy on ``market``; returns a :class:`BacktestResult` (frames are built on first access)."""
    strategy = strategy if strategy is not None else DualMACross()
    if market.n < 2:
        raise ValueError("market data needs at least 2 bars")
    args = _kernel_args(market, ignore_first_bars, cost_per_contract, starting_cash, lookinsidebar)
    rec, k, tb, tside, tq, tp, trs = K.run_single(strategy.as_row(), *args)
    options = dict(ignore_first_bars=int(ignore_first_bars), cost_per_contract=float(cost_per_contract),
                   starting_cash=float(starting_cash), lookinsidebar=bool(lookinsidebar) and market.has_minute)
    return BacktestResult(market, strategy, options, rec, int(k), tb, tside, tq, tp, trs)


# ------------------------------------------------------------------------------------------------ sweeps
def param_grid(**axes) -> pd.DataFrame:
    """Cartesian product of parameter values, e.g. ``param_grid(fast_period=range(5, 41, 5), slow_period=range(50, 201, 10), dir=[2])``.
    Unspecified parameters take the :class:`DualMACross` defaults; combinations with ``fast_period >= slow_period`` are dropped."""
    unknown = set(axes) - set(PARAM_COLUMNS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; valid: {PARAM_COLUMNS}")
    cols = {c: (list(axes[c]) if c in axes and np.iterable(axes[c]) else [axes.get(c, _DEFAULTS[c])]) for c in PARAM_COLUMNS}
    rows = list(itertools.product(*(cols[c] for c in PARAM_COLUMNS)))
    df = pd.DataFrame(rows, columns=list(PARAM_COLUMNS))
    return df[df.fast_period < df.slow_period].reset_index(drop=True)


def _as_param_frame(params) -> pd.DataFrame:
    if isinstance(params, pd.DataFrame):
        df = params.copy()
    elif isinstance(params, np.ndarray):
        if params.ndim != 2 or params.shape[1] != len(PARAM_COLUMNS):
            raise ValueError(f"array must have shape (N, {len(PARAM_COLUMNS)}) with columns {PARAM_COLUMNS}")
        df = pd.DataFrame(params, columns=list(PARAM_COLUMNS))
    elif isinstance(params, dict):
        df = pd.DataFrame(params)
    else:
        df = pd.DataFrame([p.as_dict() if isinstance(p, DualMACross) else dict(p) for p in params])
    for c in PARAM_COLUMNS:
        if c not in df.columns:
            df[c] = _DEFAULTS[c]
    return df


def sweep(market: MarketData, params, *, ignore_first_bars: int = 300, cost_per_contract: float = 0.0,
          starting_cash: float = 0.0, lookinsidebar: bool = True) -> pd.DataFrame:
    """Evaluate many strategies in one compiled call.

    ``params``: a DataFrame / dict of columns / (N, 9) array / list of :class:`DualMACross` or dicts (see :func:`param_grid`).
    Returns the parameter columns plus ``fills, final_position, ending_equity, net_pnl, ambiguous, resolved_with_minute,
    sharpe, max_drawdown, digest`` (``digest`` is a checksum of every fill, for exact comparisons between implementations).
    """
    df = _as_param_frame(params)
    P = np.ascontiguousarray(df[list(PARAM_COLUMNS)].to_numpy(dtype=np.float64))
    for k, row in enumerate(P):
        try:
            validate_params(**dict(zip(PARAM_COLUMNS, row.tolist())))
        except ValueError as e:
            raise ValueError(f"row {k}: {e}") from None
    out = np.empty((len(P), K.N_OUT))
    K.run_batch(P, out, *_kernel_args(market, ignore_first_bars, cost_per_contract, starting_cash, lookinsidebar))
    res = df[list(PARAM_COLUMNS)].copy()
    res["fills"] = out[:, K.COL_FILLS].astype(np.int64)
    res["final_position"] = out[:, K.COL_POSITION]
    res["ending_equity"] = out[:, K.COL_EQUITY]
    res["net_pnl"] = out[:, K.COL_EQUITY] - float(starting_cash)
    res["ambiguous"] = out[:, K.COL_AMBIGUOUS].astype(np.int64)
    res["resolved_with_minute"] = out[:, K.COL_RESOLVED].astype(np.int64)
    res["sharpe"] = out[:, K.COL_SHARPE]
    res["max_drawdown"] = out[:, K.COL_MAXDD]
    res["digest"] = out[:, K.COL_DIGEST]
    return res


def warmup() -> float:
    """Compile (or load from numba's on-disk cache) every kernel, so the first real call is not slowed down. Returns seconds."""
    import time
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    n = 700
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 0.5
    l = np.minimum(o, c) - 0.5
    ts = (np.arange(n, dtype=np.int64) + 1) * _NS_PER_DAY
    mts = np.repeat(ts, 4) - np.tile(np.array([3, 2, 1, 0], np.int64), n) * 60_000_000_000
    md = MarketData.from_arrays(ts, o, h, l, c, tick_size=0.25, big_point_value=50.0, symbol="WARMUP", minute_ts=mts,
                                minute_open=np.repeat(o, 4), minute_high=np.repeat(h, 4), minute_low=np.repeat(l, 4))
    r = backtest(md, DualMACross(fast_period=5, slow_period=20, atr_period=10, s=0.3, x=0.3))
    _ = (r.trades, r.bars, r.daily_pnl, r.signals, r.indicators, r.summary)
    sweep(md, param_grid(fast_period=[5], slow_period=[20], atr_period=[10], s=[0.3], x=[0.3], dir=[0, 1, 2]))
    return time.perf_counter() - t0
