from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import read_ts
from alib.execution_engine import (
    EngineConfig,
    EngineResult,
    _fill_price_limit,
    _fill_price_stop,
    _prepare_signals,
    _resolve_intrabar_exit,
    _resolve_risk_price,
    _round_price_to_tick,
    _signed_qty,
    _validate_ohlc,
    load_slippage_by_symbol,
    resolve_cost_per_contract,
)


@dataclass(frozen=True)
class LookInsideBarConfig:
    enabled: bool = True
    minute_dat_path: str | Path | None = None
    minute_ohlc: pd.DataFrame | None = None


class _MinuteDayCache:
    def __init__(self, minute_ohlc: pd.DataFrame):
        frame = _validate_ohlc(minute_ohlc)
        frame = frame.sort_index()
        self._idx = pd.DatetimeIndex(frame.index)
        self._open = frame["open"].to_numpy(dtype=float, copy=False)
        self._high = frame["high"].to_numpy(dtype=float, copy=False)
        self._low = frame["low"].to_numpy(dtype=float, copy=False)

    def iter_between(self, *, start_exclusive: pd.Timestamp | None, end_inclusive: pd.Timestamp):
        if len(self._idx) == 0:
            return
        if start_exclusive is None:
            s = 0
        else:
            s = int(self._idx.searchsorted(pd.Timestamp(start_exclusive), side="right"))
        e = int(self._idx.searchsorted(pd.Timestamp(end_inclusive), side="right"))
        if e <= s:
            return
        for i in range(s, e):
            yield float(self._open[i]), float(self._high[i]), float(self._low[i])

    def _window_bounds(
        self,
        *,
        start_exclusive: pd.Timestamp | None,
        end_inclusive: pd.Timestamp,
    ) -> tuple[int, int]:
        if len(self._idx) == 0:
            return 0, 0
        if start_exclusive is None:
            s = 0
        else:
            s = int(self._idx.searchsorted(pd.Timestamp(start_exclusive), side="right"))
        e = int(self._idx.searchsorted(pd.Timestamp(end_inclusive), side="right"))
        return s, e

    def resolve_entry_order(
        self,
        *,
        start_exclusive: pd.Timestamp | None,
        end_inclusive: pd.Timestamp,
        side: int,
        entry_type: str,
        entry_price: float | None,
        entry_stop_price: float | None,
        entry_limit_price: float | None,
        armed: bool = False,
        limit_orders_price_improvement: bool,
    ) -> tuple[float | None, bool]:
        s, e = self._window_bounds(start_exclusive=start_exclusive, end_inclusive=end_inclusive)
        if e <= s:
            return None, bool(armed)
        open_w = self._open[s:e]
        high_w = self._high[s:e]
        low_w = self._low[s:e]

        if entry_type == "limit" and entry_price is not None:
            mask = (low_w <= float(entry_price)) if side > 0 else (high_w >= float(entry_price))
            hits = np.flatnonzero(mask)
            if len(hits):
                j = int(hits[0])
                return _fill_price_limit(
                    side,
                    float(entry_price),
                    float(open_w[j]),
                    allow_price_improvement=limit_orders_price_improvement,
                ), bool(armed)
            return None, bool(armed)

        if entry_type == "stop" and entry_price is not None:
            mask = (high_w >= float(entry_price)) if side > 0 else (low_w <= float(entry_price))
            hits = np.flatnonzero(mask)
            if len(hits):
                j = int(hits[0])
                return _fill_price_stop(side, float(entry_price), float(open_w[j])), bool(armed)
            return None, bool(armed)

        if entry_type == "stop_limit" and entry_stop_price is not None and entry_limit_price is not None:
            is_armed = bool(armed)
            start_j = 0
            if not is_armed:
                arm_mask = (
                    high_w >= float(entry_stop_price)
                    if side > 0
                    else low_w <= float(entry_stop_price)
                )
                arm_hits = np.flatnonzero(arm_mask)
                if not len(arm_hits):
                    return None, False
                start_j = int(arm_hits[0])
                is_armed = True

            limit_high_w = high_w[start_j:]
            limit_low_w = low_w[start_j:]
            limit_mask = (
                limit_low_w <= float(entry_limit_price)
                if side > 0
                else limit_high_w >= float(entry_limit_price)
            )
            limit_hits = np.flatnonzero(limit_mask)
            if len(limit_hits):
                j = start_j + int(limit_hits[0])
                return _fill_price_limit(
                    side,
                    float(entry_limit_price),
                    float(open_w[j]),
                    allow_price_improvement=limit_orders_price_improvement,
                ), is_armed
            return None, is_armed

        return None, bool(armed)


def _load_minute_ohlc_from_dat(path: str | Path) -> pd.DataFrame:
    md = read_ts.read_ts_ohlcv_dat_one(str(path))
    d = md.data.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    out = pd.DataFrame(
        {
            "datetime": d["datetime"],
            "open": pd.to_numeric(d["open"], errors="coerce"),
            "high": pd.to_numeric(d["high"], errors="coerce"),
            "low": pd.to_numeric(d["low"], errors="coerce"),
            "close": pd.to_numeric(d["close"], errors="coerce"),
        }
    ).dropna(subset=["datetime", "open", "high", "low", "close"])
    return out.set_index("datetime").sort_index()


def _is_ambiguous_exit_bar(
    *,
    side: int,
    low_p: float,
    high_p: float,
    stop_price: float | None,
    target_price: float | None,
    extra_limit_price: float | None,
    extra_stop_price: float | None,
) -> bool:
    # Ambiguous if at least one adverse and one favorable exit candidate are
    # both touched inside the same bar. Daily OHLC cannot tell ordering.
    favorable_hits: list[float] = []
    adverse_hits: list[float] = []

    if side > 0:
        if target_price is not None and high_p >= float(target_price):
            favorable_hits.append(float(target_price))
        if extra_limit_price is not None and high_p >= float(extra_limit_price):
            favorable_hits.append(float(extra_limit_price))
        if stop_price is not None and low_p <= float(stop_price):
            adverse_hits.append(float(stop_price))
        if extra_stop_price is not None and low_p <= float(extra_stop_price):
            adverse_hits.append(float(extra_stop_price))
    else:
        if target_price is not None and low_p <= float(target_price):
            favorable_hits.append(float(target_price))
        if extra_limit_price is not None and low_p <= float(extra_limit_price):
            favorable_hits.append(float(extra_limit_price))
        if stop_price is not None and high_p >= float(stop_price):
            adverse_hits.append(float(stop_price))
        if extra_stop_price is not None and high_p >= float(extra_stop_price):
            adverse_hits.append(float(extra_stop_price))

    return bool(favorable_hits) and bool(adverse_hits)


def _resolve_with_lookinsidebar(
    *,
    start_exclusive: pd.Timestamp | None,
    end_inclusive: pd.Timestamp,
    side: int,
    stop_price: float | None,
    target_price: float | None,
    exit_type: str,
    exit_price: float | None,
    extra_limit_price: float | None,
    extra_stop_price: float | None,
    bar_path: str,
    limit_orders_price_improvement: bool,
    tick_size: float | None,
    minute_cache: _MinuteDayCache | None,
) -> tuple[float | None, str | None]:
    if minute_cache is None:
        return None, None
    for open_p, high_p, low_p in minute_cache.iter_between(
        start_exclusive=start_exclusive,
        end_inclusive=end_inclusive,
    ):
        px, reason = _resolve_intrabar_exit(
            side=side,
            open_p=open_p,
            high_p=high_p,
            low_p=low_p,
            stop_price=stop_price,
            target_price=target_price,
            exit_type=exit_type,
            exit_price=exit_price,
            extra_limit_price=extra_limit_price,
            extra_stop_price=extra_stop_price,
            bar_path=bar_path,  # keep same policy at minute level for consistency
            limit_orders_price_improvement=limit_orders_price_improvement,
            tick_size=tick_size,
        )
        if px is not None:
            return float(px), reason
    return None, None


def _resolve_entry_with_lookinsidebar(
    *,
    start_exclusive: pd.Timestamp | None,
    end_inclusive: pd.Timestamp,
    side: int,
    entry_type: str,
    entry_price: float | None,
    entry_stop_price: float | None,
    entry_limit_price: float | None,
    armed: bool = False,
    limit_orders_price_improvement: bool,
    minute_cache: _MinuteDayCache | None,
) -> tuple[float | None, bool]:
    if minute_cache is None:
        return None, armed
    return minute_cache.resolve_entry_order(
        start_exclusive=start_exclusive,
        end_inclusive=end_inclusive,
        side=side,
        entry_type=entry_type,
        entry_price=entry_price,
        entry_stop_price=entry_stop_price,
        entry_limit_price=entry_limit_price,
        armed=armed,
        limit_orders_price_improvement=limit_orders_price_improvement,
    )


def run_signal_engine_lookinsidebar(
    *,
    ohlc: pd.DataFrame,
    signals: pd.DataFrame,
    config: EngineConfig,
    lookinsidebar: LookInsideBarConfig | None = None,
) -> EngineResult:
    frame = _validate_ohlc(ohlc)
    sig = _prepare_signals(signals, frame.index, config)
    if config.big_point_value <= 0.0:
        raise ValueError("big_point_value must be > 0.")
    bpv = float(config.big_point_value)
    tick_size = float(config.tick_size) if config.tick_size is not None else None

    if config.cost_per_contract is not None:
        cost = float(max(0.0, config.cost_per_contract))
        cost_source = "config"
    else:
        smap = load_slippage_by_symbol(config.slippage_xlsx) if config.slippage_xlsx else {}
        resolved = resolve_cost_per_contract(config.symbol, smap)
        if resolved is None:
            warnings.warn(
                f"No slippage+commission found for symbol={config.symbol}. Using 0.0 cost_per_contract.",
                stacklevel=2,
            )
            resolved = 0.0
        cost = float(max(0.0, resolved))
        cost_source = str(config.slippage_xlsx) if config.slippage_xlsx else "none"

    minute_cache: _MinuteDayCache | None = None
    minute_source_available = False
    minute_loaded = False
    ambiguous_bars = 0
    resolved_with_minute = 0
    entry_bars_checked_with_minute = 0
    entries_resolved_with_minute = 0
    lib_cfg = lookinsidebar if lookinsidebar is not None else LookInsideBarConfig(enabled=False)
    if lib_cfg.enabled:
        minute_source_available = (lib_cfg.minute_ohlc is not None) or (lib_cfg.minute_dat_path is not None)

    def ensure_minute_cache_loaded() -> _MinuteDayCache | None:
        nonlocal minute_cache, minute_loaded
        if minute_cache is not None:
            return minute_cache
        if not lib_cfg.enabled:
            return None
        if minute_loaded:
            return None
        minute_loaded = True
        try:
            if lib_cfg.minute_ohlc is not None:
                minute_cache = _MinuteDayCache(lib_cfg.minute_ohlc)
            elif lib_cfg.minute_dat_path is not None:
                minute_cache = _MinuteDayCache(_load_minute_ohlc_from_dat(lib_cfg.minute_dat_path))
        except Exception:
            minute_cache = None
        return minute_cache

    cash = float(config.starting_cash)
    position = 0.0
    entry_price = np.nan
    stop_type = "none"
    stop_value = np.nan
    target_type = "none"
    target_value = np.nan
    trail_anchor = np.nan
    pending_next_open: dict | None = None
    resting_entry: dict | None = None

    trades: list[dict] = []
    bars: list[dict] = []
    prev_equity = cash

    idx = frame.index
    open_arr = frame["open"].to_numpy(dtype=float, copy=False)
    high_arr = frame["high"].to_numpy(dtype=float, copy=False)
    low_arr = frame["low"].to_numpy(dtype=float, copy=False)
    close_arr = frame["close"].to_numpy(dtype=float, copy=False)

    entry_side_arr = sig["entry_side"].to_numpy(dtype=int, copy=False)
    qty_arr = sig["qty"].to_numpy(dtype=float, copy=False)
    entry_type_arr = sig["entry_type"].astype(str).to_numpy(copy=False)
    entry_price_arr = sig["entry_price"].to_numpy(dtype=float, copy=False)
    entry_stop_price_arr = sig["entry_stop_price"].to_numpy(dtype=float, copy=False)
    entry_limit_price_arr = sig["entry_limit_price"].to_numpy(dtype=float, copy=False)
    exit_signal_arr = sig["exit_signal"].to_numpy(dtype=int, copy=False)
    exit_type_arr = sig["exit_type"].astype(str).to_numpy(copy=False)
    exit_price_arr = sig["exit_price"].to_numpy(dtype=float, copy=False)
    exit_limit_price_long_arr = sig["exit_limit_price_long"].to_numpy(dtype=float, copy=False)
    exit_limit_price_short_arr = sig["exit_limit_price_short"].to_numpy(dtype=float, copy=False)
    exit_stop_price_long_arr = sig["exit_stop_price_long"].to_numpy(dtype=float, copy=False)
    exit_stop_price_short_arr = sig["exit_stop_price_short"].to_numpy(dtype=float, copy=False)
    stop_type_arr = sig["stop_type"].astype(str).to_numpy(copy=False)
    stop_value_arr = sig["stop_value"].to_numpy(dtype=float, copy=False)
    target_type_arr = sig["target_type"].astype(str).to_numpy(copy=False)
    target_value_arr = sig["target_value"].to_numpy(dtype=float, copy=False)
    ignore_first_bars = int(max(0, config.ignore_first_bars))

    def fill(ts, side: int, qty: float, px: float, reason: str) -> None:
        nonlocal cash, position
        px_filled = _round_price_to_tick(float(px), tick_size)
        signed = _signed_qty(side, qty)
        comm = abs(qty) * cost
        cash -= signed * px_filled * bpv
        cash -= comm
        position += signed
        trades.append(
            {
                "timestamp": ts,
                "side": "BUY" if side > 0 else "SELL",
                "qty": float(abs(qty)),
                "price": float(px_filled),
                "commission": float(comm),
                "reason": reason,
                "position_after": float(position),
            }
        )

    def flat_position() -> None:
        nonlocal position, entry_price, stop_type, stop_value, target_type, target_value, trail_anchor
        position = 0.0
        entry_price = np.nan
        stop_type = "none"
        stop_value = np.nan
        target_type = "none"
        target_value = np.nan
        trail_anchor = np.nan

    def resolve_entry_order_price(
        side: int,
        entry_type: str,
        price: float,
        stop_price: float,
        limit_price: float,
        *,
        armed: bool = False,
    ) -> tuple[float | None, bool]:
        nonlocal entry_bars_checked_with_minute, entries_resolved_with_minute
        entry_px = None if np.isnan(price) else float(price)
        stop_px = None if np.isnan(stop_price) else float(stop_price)
        limit_px = None if np.isnan(limit_price) else float(limit_price)
        if entry_type not in {"limit", "stop", "stop_limit"}:
            return None, armed

        if lib_cfg.enabled:
            cache = ensure_minute_cache_loaded()
            if cache is not None:
                entry_bars_checked_with_minute += 1
                px, is_armed = _resolve_entry_with_lookinsidebar(
                    start_exclusive=idx[i - 1] if i > 0 else None,
                    end_inclusive=ts,
                    side=side,
                    entry_type=entry_type,
                    entry_price=entry_px,
                    entry_stop_price=stop_px,
                    entry_limit_price=limit_px,
                    armed=armed,
                    limit_orders_price_improvement=bool(config.limit_orders_price_improvement),
                    minute_cache=cache,
                )
                if px is not None:
                    entries_resolved_with_minute += 1
                return px, is_armed

        if entry_type == "limit" and entry_px is not None:
            if side > 0 and low_p <= entry_px:
                return _fill_price_limit(
                    side,
                    entry_px,
                    open_p,
                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                ), armed
            if side < 0 and high_p >= entry_px:
                return _fill_price_limit(
                    side,
                    entry_px,
                    open_p,
                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                ), armed
        elif entry_type == "stop" and entry_px is not None:
            if side > 0 and high_p >= entry_px:
                return _fill_price_stop(side, entry_px, open_p), armed
            if side < 0 and low_p <= entry_px:
                return _fill_price_stop(side, entry_px, open_p), armed
        elif entry_type == "stop_limit" and stop_px is not None and limit_px is not None:
            is_armed = bool(armed)
            if not is_armed:
                is_armed = (high_p >= stop_px) if side > 0 else (low_p <= stop_px)
            if is_armed:
                if side > 0 and low_p <= limit_px:
                    return _fill_price_limit(
                        side,
                        limit_px,
                        open_p,
                        allow_price_improvement=bool(config.limit_orders_price_improvement),
                    ), is_armed
                if side < 0 and high_p >= limit_px:
                    return _fill_price_limit(
                        side,
                        limit_px,
                        open_p,
                        allow_price_improvement=bool(config.limit_orders_price_improvement),
                    ), is_armed
            return None, is_armed
        return None, armed

    for i in range(len(frame)):
        ts = idx[i]
        open_p = float(open_arr[i])
        high_p = float(high_arr[i])
        low_p = float(low_arr[i])
        close_p = float(close_arr[i])
        exited_this_bar = False
        exit_signal_i = int(exit_signal_arr[i])
        exit_type_i = str(exit_type_arr[i])
        exit_price_i = float(exit_price_arr[i]) if not np.isnan(exit_price_arr[i]) else np.nan
        desired_side = int(entry_side_arr[i])
        signal_qty = float(qty_arr[i])
        etype = str(entry_type_arr[i])
        stop_type_i = str(stop_type_arr[i])
        stop_value_i = float(stop_value_arr[i]) if not np.isnan(stop_value_arr[i]) else np.nan
        target_type_i = str(target_type_arr[i])
        target_value_i = float(target_value_arr[i]) if not np.isnan(target_value_arr[i]) else np.nan
        entry_price_i = float(entry_price_arr[i]) if not np.isnan(entry_price_arr[i]) else np.nan
        entry_stop_price_i = float(entry_stop_price_arr[i]) if not np.isnan(entry_stop_price_arr[i]) else np.nan
        entry_limit_price_i = float(entry_limit_price_arr[i]) if not np.isnan(entry_limit_price_arr[i]) else np.nan
        is_active_bar = i >= ignore_first_bars

        if is_active_bar and pending_next_open is not None:
            act = pending_next_open["action"]
            if act == "ENTER":
                fill(ts, pending_next_open["side"], pending_next_open["qty"], open_p, "ENTRY")
                entry_price = float(open_p)
                stop_type = pending_next_open["stop_type"]
                stop_value = pending_next_open["stop_value"]
                target_type = pending_next_open["target_type"]
                target_value = pending_next_open["target_value"]
                trail_anchor = float(open_p)
            elif act == "EXIT":
                if position > 0:
                    fill(ts, -1, abs(position), open_p, "EXIT_SIGNAL")
                elif position < 0:
                    fill(ts, 1, abs(position), open_p, "EXIT_SIGNAL")
                flat_position()
                exited_this_bar = True
            elif act == "REVERSE":
                if position > 0:
                    fill(ts, -1, abs(position), open_p, "EXIT_REV")
                elif position < 0:
                    fill(ts, 1, abs(position), open_p, "EXIT_REV")
                fill(ts, pending_next_open["side"], pending_next_open["qty"], open_p, "ENTRY_REV")
                entry_price = float(open_p)
                stop_type = pending_next_open["stop_type"]
                stop_value = pending_next_open["stop_value"]
                target_type = pending_next_open["target_type"]
                target_value = pending_next_open["target_value"]
                trail_anchor = float(open_p)
                exited_this_bar = True
            pending_next_open = None

        if is_active_bar and position == 0 and resting_entry is not None:
            r_side = int(resting_entry["side"])
            r_type = str(resting_entry["entry_type"])
            px, armed = resolve_entry_order_price(
                r_side,
                r_type,
                float(resting_entry.get("entry_price", np.nan)),
                float(resting_entry.get("entry_stop_price", np.nan)),
                float(resting_entry.get("entry_limit_price", np.nan)),
                armed=bool(resting_entry.get("armed", False)),
            )
            if resting_entry is not None:
                resting_entry["armed"] = armed
            if px is not None:
                fill(ts, r_side, resting_entry["qty"], px, "ENTRY")
                entry_price = float(px)
                stop_type = resting_entry["stop_type"]
                stop_value = resting_entry["stop_value"]
                target_type = resting_entry["target_type"]
                target_value = resting_entry["target_value"]
                trail_anchor = float(px)
                resting_entry = None

        if is_active_bar and position != 0:
            if stop_type_i in ("none", "", "nan"):
                stop_type = "none"
                stop_value = np.nan
            elif not np.isnan(stop_value_i):
                stop_type = stop_type_i
                stop_value = stop_value_i
            if target_type_i in ("none", "", "nan"):
                target_type = "none"
                target_value = np.nan
            elif not np.isnan(target_value_i):
                target_type = target_type_i
                target_value = target_value_i

            side = 1 if position > 0 else -1
            exit_qty = abs(position)
            stv = float(stop_value) if pd.notna(stop_value) else None
            tgv = float(target_value) if pd.notna(target_value) else None
            anchor = float(trail_anchor) if pd.notna(trail_anchor) else None
            dyn_limit_px = (
                float(exit_limit_price_long_arr[i]) if side > 0 and not np.isnan(exit_limit_price_long_arr[i])
                else float(exit_limit_price_short_arr[i]) if side < 0 and not np.isnan(exit_limit_price_short_arr[i])
                else None
            )
            dyn_stop_px = (
                float(exit_stop_price_long_arr[i]) if side > 0 and not np.isnan(exit_stop_price_long_arr[i])
                else float(exit_stop_price_short_arr[i]) if side < 0 and not np.isnan(exit_stop_price_short_arr[i])
                else None
            )
            stop_px, target_px = _resolve_risk_price(
                side=side,
                entry_price=float(entry_price),
                qty=exit_qty,
                stop_type=stop_type,
                stop_value=stv,
                target_type=target_type,
                target_value=tgv,
                bpv=bpv,
                trail_anchor=anchor,
                tick_size=tick_size,
            )

            ex_px: float | None
            ex_reason: str | None
            if lib_cfg.enabled and _is_ambiguous_exit_bar(
                side=side,
                low_p=low_p,
                high_p=high_p,
                stop_price=stop_px,
                target_price=target_px,
                extra_limit_price=dyn_limit_px,
                extra_stop_price=dyn_stop_px,
            ):
                ambiguous_bars += 1
                cache = ensure_minute_cache_loaded()
                ex_px, ex_reason = _resolve_with_lookinsidebar(
                    start_exclusive=idx[i - 1] if i > 0 else None,
                    end_inclusive=ts,
                    side=side,
                    stop_price=stop_px,
                    target_price=target_px,
                    exit_type=exit_type_i if exit_signal_i == 1 else "none",
                    exit_price=exit_price_i if (exit_signal_i == 1 and not np.isnan(exit_price_i)) else None,
                    extra_limit_price=dyn_limit_px,
                    extra_stop_price=dyn_stop_px,
                    bar_path=config.bar_path,
                    limit_orders_price_improvement=bool(config.limit_orders_price_improvement),
                    tick_size=tick_size,
                    minute_cache=cache,
                )
                if ex_px is not None:
                    resolved_with_minute += 1
                if ex_px is None:
                    ex_px, ex_reason = _resolve_intrabar_exit(
                        side=side,
                        open_p=open_p,
                        high_p=high_p,
                        low_p=low_p,
                        stop_price=stop_px,
                        target_price=target_px,
                        exit_type=exit_type_i if exit_signal_i == 1 else "none",
                        exit_price=exit_price_i if (exit_signal_i == 1 and not np.isnan(exit_price_i)) else None,
                        extra_limit_price=dyn_limit_px,
                        extra_stop_price=dyn_stop_px,
                        bar_path=config.bar_path,
                        limit_orders_price_improvement=bool(config.limit_orders_price_improvement),
                        tick_size=tick_size,
                    )
            else:
                ex_px, ex_reason = _resolve_intrabar_exit(
                    side=side,
                    open_p=open_p,
                    high_p=high_p,
                    low_p=low_p,
                    stop_price=stop_px,
                    target_price=target_px,
                    exit_type=exit_type_i if exit_signal_i == 1 else "none",
                    exit_price=exit_price_i if (exit_signal_i == 1 and not np.isnan(exit_price_i)) else None,
                    extra_limit_price=dyn_limit_px,
                    extra_stop_price=dyn_stop_px,
                    bar_path=config.bar_path,
                    limit_orders_price_improvement=bool(config.limit_orders_price_improvement),
                    tick_size=tick_size,
                )
            if ex_px is not None:
                fill(ts, -side, exit_qty, ex_px, ex_reason or "EXIT")
                flat_position()
                exited_this_bar = True

        if is_active_bar and position != 0 and exit_signal_i == 1:
            if exit_type_i == "mkt_close":
                fill(ts, -1 if position > 0 else 1, abs(position), close_p, "EXIT_SIGNAL")
                flat_position()
                exited_this_bar = True
            elif exit_type_i == "mkt_next_open":
                pending_next_open = {"action": "EXIT"}

        if is_active_bar and desired_side != 0 and not (exited_this_bar and not config.allow_same_bar_reentry_after_exit):
            if position == 0:
                if etype == "mkt_close":
                    fill(ts, desired_side, signal_qty, close_p, "ENTRY")
                    entry_price = float(close_p)
                    stop_type = stop_type_i
                    stop_value = stop_value_i
                    target_type = target_type_i
                    target_value = target_value_i
                    trail_anchor = float(close_p)
                elif etype == "mkt_next_open":
                    pending_next_open = {
                        "action": "ENTER",
                        "side": desired_side,
                        "qty": signal_qty,
                        "stop_type": stop_type_i,
                        "stop_value": stop_value_i,
                        "target_type": target_type_i,
                        "target_value": target_value_i,
                    }
                else:
                    if etype in {"limit", "stop"}:
                        px, _ = resolve_entry_order_price(
                            desired_side,
                            etype,
                            entry_price_i,
                            entry_stop_price_i,
                            entry_limit_price_i,
                        )
                        if px is not None:
                            fill(ts, desired_side, signal_qty, px, "ENTRY")
                            entry_price = float(px)
                            stop_type = stop_type_i
                            stop_value = stop_value_i
                            target_type = target_type_i
                            target_value = target_value_i
                            trail_anchor = float(px)
                        else:
                            resting_entry = {
                                "side": desired_side,
                                "qty": signal_qty,
                                "entry_type": etype,
                                "entry_price": entry_price_i if not np.isnan(entry_price_i) else np.nan,
                                "stop_type": stop_type_i,
                                "stop_value": stop_value_i,
                                "target_type": target_type_i,
                                "target_value": target_value_i,
                            }
                    elif etype == "stop_limit":
                        resting_entry = {
                            "side": desired_side,
                            "qty": signal_qty,
                            "entry_type": etype,
                            "entry_stop_price": entry_stop_price_i if not np.isnan(entry_stop_price_i) else np.nan,
                            "entry_limit_price": entry_limit_price_i if not np.isnan(entry_limit_price_i) else np.nan,
                            "armed": False,
                            "stop_type": stop_type_i,
                            "stop_value": stop_value_i,
                            "target_type": target_type_i,
                            "target_value": target_value_i,
                        }
            else:
                current_side = 1 if position > 0 else -1
                if desired_side != current_side and config.allow_reversal:
                    if etype == "mkt_close":
                        fill(ts, -current_side, abs(position), close_p, "EXIT_REV")
                        fill(ts, desired_side, signal_qty, close_p, "ENTRY_REV")
                        entry_price = float(close_p)
                        stop_type = stop_type_i
                        stop_value = stop_value_i
                        target_type = target_type_i
                        target_value = target_value_i
                        trail_anchor = float(close_p)
                    elif etype == "mkt_next_open":
                        pending_next_open = {
                            "action": "REVERSE",
                            "side": desired_side,
                            "qty": signal_qty,
                            "stop_type": stop_type_i,
                            "stop_value": stop_value_i,
                            "target_type": target_type_i,
                            "target_value": target_value_i,
                        }
                    elif etype in {"limit", "stop"}:
                        px, _ = resolve_entry_order_price(
                            desired_side,
                            etype,
                            entry_price_i,
                            entry_stop_price_i,
                            entry_limit_price_i,
                        )
                        if px is not None:
                            fill(ts, -current_side, abs(position), px, "EXIT_REV")
                            fill(ts, desired_side, signal_qty, px, "ENTRY_REV")
                            entry_price = float(px)
                            stop_type = stop_type_i
                            stop_value = stop_value_i
                            target_type = target_type_i
                            target_value = target_value_i
                            trail_anchor = float(px)

        if position > 0 and str(stop_type).startswith("trailing_"):
            base = float(trail_anchor) if pd.notna(trail_anchor) else float(high_p)
            trail_anchor = max(base, high_p)
        elif position < 0 and str(stop_type).startswith("trailing_"):
            base = float(trail_anchor) if pd.notna(trail_anchor) else float(low_p)
            trail_anchor = min(base, low_p)

        equity = cash + position * close_p * bpv
        bar_pnl = equity - prev_equity
        prev_equity = equity
        bars.append(
            {
                "timestamp": ts,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "position": position,
                "cash": cash,
                "equity": equity,
                "bar_pnl": bar_pnl,
                "pending_next_open": None if pending_next_open is None else pending_next_open["action"],
                "resting_entry_type": None if resting_entry is None else resting_entry.get("entry_type"),
                "resting_entry_armed": None if resting_entry is None else resting_entry.get("armed"),
                "entry_price": entry_price,
                "stop_type": stop_type,
                "stop_value": stop_value,
                "target_type": target_type,
                "target_value": target_value,
                "trail_anchor": trail_anchor,
            }
        )

    bars_df = pd.DataFrame(bars).set_index("timestamp")
    trades_df = pd.DataFrame(trades).set_index("timestamp") if trades else pd.DataFrame(
        columns=["side", "qty", "price", "commission", "reason", "position_after"]
    )
    daily_pnl = bars_df["bar_pnl"].groupby(bars_df.index.normalize()).sum()
    daily_pnl.name = "daily_pnl"

    total_comm = float(trades_df["commission"].sum()) if not trades_df.empty else 0.0
    end_eq = float(bars_df["equity"].iloc[-1]) if len(bars_df) else float(config.starting_cash)
    summary: dict[str, float | str] = {
        "symbol": config.symbol,
        "bars": float(len(bars_df)),
        "fills": float(len(trades_df)),
        "final_position": float(position),
        "net_pnl": float(end_eq - config.starting_cash),
        "total_commission": total_comm,
        "ending_equity": end_eq,
        "cost_per_contract": float(cost),
        "cost_source": cost_source,
        "bar_path": config.bar_path,
        "ignore_first_bars": float(ignore_first_bars),
        "lookinsidebar_enabled": "1" if lib_cfg.enabled else "0",
        "lookinsidebar_has_minute_source": "1" if minute_source_available else "0",
        "lookinsidebar_loaded_minute_data": "1" if minute_cache is not None else "0",
        "lookinsidebar_ambiguous_bars": float(ambiguous_bars),
        "lookinsidebar_resolved_with_minute": float(resolved_with_minute),
        "lookinsidebar_entry_bars_checked_with_minute": float(entry_bars_checked_with_minute),
        "lookinsidebar_entries_resolved_with_minute": float(entries_resolved_with_minute),
    }
    return EngineResult(bars=bars_df, trades=trades_df, daily_pnl=daily_pnl, summary=summary)
