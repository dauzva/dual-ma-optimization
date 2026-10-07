from __future__ import annotations

import numpy as np
import pandas as pd


def generateDualMACrossSignals(
    ohlc: pd.DataFrame,
    *,
    fast_period: int = 20,
    slow_period: int = 60,
    atr_period: int = 20,
    s: float = 2.0,
    x: float = 3.0,
    dir: int = 2,
    poz: int = -2,
    qty_atr_period: int = 50,
    risk_dollars: float = 10000.0,
    big_point_value: float = 1.0,
) -> pd.DataFrame:
    """SMA crosses, next-open execution, and fixed ATR stop/target brackets.

    A bullish/bearish cross enters long/short, subject to ``dir`` (0/1/2 =
    short/long/both). An opposite cross exits a one-sided position or reverses
    in both-direction mode using the engine's standard allow_reversal=True.
    Equality holds the previous MA regime; warmup alone is not a cross.
    After a protective exit, a new cross is required to enter again.

    ``s`` and ``x`` are stop and target ATR multiples (zero disables that leg).
    ATR is the simple average of TrueRange, frozen at the signal bar's close.
    Raw bracket prices are anchored to the following open and carried forward.
    This preserves protections on non-signal bars and prevents the next cross
    from changing the old position's intrabar risk before its reversal fills.
    The shared engine owns fills, 1-minute look-inside-bar, and tick rounding.
    """
    for name, value in (
        ("fast_period", fast_period), ("slow_period", slow_period),
        ("atr_period", atr_period), ("qty_atr_period", qty_atr_period),
    ):
        if not np.isfinite(value) or int(value) != value or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period.")
    if dir not in (0, 1, 2):
        raise ValueError("dir must be 0 (short), 1 (long), or 2 (both).")
    for name, value in (("s", s), ("x", x)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    for name, value in (("big_point_value", big_point_value), ("risk_dollars", risk_dollars)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if not np.isfinite(poz) or int(poz) != poz:
        raise ValueError("poz must be an integer.")
    if not {"open", "high", "low", "close"}.issubset(ohlc.columns):
        raise ValueError("OHLC must contain open/high/low/close columns.")

    open_ = pd.to_numeric(ohlc["open"], errors="coerce")
    high = pd.to_numeric(ohlc["high"], errors="coerce")
    low = pd.to_numeric(ohlc["low"], errors="coerce")
    close = pd.to_numeric(ohlc["close"], errors="coerce")
    fast = close.rolling(int(fast_period), min_periods=int(fast_period)).mean()
    slow = close.rolling(int(slow_period), min_periods=int(slow_period)).mean()
    regime = np.sign(fast - slow).replace(0.0, np.nan).ffill()
    previous_regime = regime.shift(1)
    cross_up = (regime == 1) & (previous_regime == -1)
    cross_down = (regime == -1) & (previous_regime == 1)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()
    ready = atr.notna() & (atr > 0.0)
    entry_side = pd.Series(0, index=ohlc.index, dtype=int)
    if dir != 0:
        entry_side.loc[cross_up & ready] = 1
    if dir != 1:
        entry_side.loc[cross_down & ready] = -1

    if int(poz) == -2:
        qty_atr = tr.rolling(int(qty_atr_period), min_periods=1).mean()
        raw_qty = float(risk_dollars) / (qty_atr * float(big_point_value)).where(qty_atr > 0.0)
        # Contract sizing: Round(risk / (ATR * BPV) + 0.5, 0), minimum 1.
        qty = np.floor(raw_qty + 1.0).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=1.0)
    else:
        qty = pd.Series(float(max(1, abs(int(poz)))), index=ohlc.index)

    signals = pd.DataFrame(index=ohlc.index)
    signals["entry_side"] = entry_side
    signals["entry_type"] = "mkt_next_open"
    signals["qty"] = qty
    # In both-direction mode the opposite entry closes/reverses the position.
    # For one-sided mode, the disallowed-direction cross is an exit only.
    signals["exit_signal"] = (cross_down if dir == 1 else cross_up if dir == 0 else False)
    signals["exit_signal"] = signals["exit_signal"].astype(int)
    signals["exit_type"] = "mkt_next_open"

    fill_side = entry_side.shift(1).fillna(0)
    entry_bar = fill_side != 0
    entry_atr = atr.shift(1)
    signals["stop_type"] = "price" if s > 0 else "none"
    signals["stop_value"] = (
        (open_ - fill_side * entry_atr * float(s)).where(entry_bar).ffill()
        if s > 0 else np.nan
    )
    signals["target_type"] = "price" if x > 0 else "none"
    signals["target_value"] = (
        (open_ + fill_side * entry_atr * float(x)).where(entry_bar).ffill()
        if x > 0 else np.nan
    )
    return signals
