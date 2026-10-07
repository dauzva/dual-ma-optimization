from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import re
import warnings
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd


BarPath = Literal["O-H-L-C", "O-L-H-C", "ADAPTIVE_OPEN_DISTANCE"]
EntryType = Literal["mkt_close", "mkt_next_open", "limit", "stop", "stop_limit"]
ExitType = Literal["mkt_close", "mkt_next_open", "limit", "stop"]
StopType = Literal["none", "price", "dollar", "dollar_per_contract", "trailing_price", "trailing_dollar"]
TargetType = Literal["none", "price", "dollar"]


@dataclass(frozen=True)
class EngineConfig:
    symbol: str
    big_point_value: float
    tick_size: float | None = None
    bar_path: BarPath = "O-H-L-C"
    allow_reversal: bool = True
    allow_same_bar_reentry_after_exit: bool = True
    default_entry_type: EntryType = "mkt_next_open"
    default_exit_type: ExitType = "mkt_next_open"
    cost_per_contract: float | None = None
    slippage_xlsx: str | Path | None = None
    starting_cash: float = 0.0
    limit_orders_price_improvement: bool = True
    ignore_first_bars: int = 300


@dataclass(frozen=True)
class EngineResult:
    bars: pd.DataFrame
    trades: pd.DataFrame
    daily_pnl: pd.Series
    summary: dict[str, float | str]


def load_slippage_by_symbol(path: str | Path) -> dict[str, float]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    out: dict[str, float] = {}
    xlsx_path = Path(path)
    if not xlsx_path.exists():
        return out

    with zipfile.ZipFile(xlsx_path) as workbook:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            shared_strings_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            for item in shared_strings_root.findall("a:si", ns):
                texts = [node.text or "" for node in item.iterfind(".//a:t", ns)]
                shared_strings.append("".join(texts))
        sheet_root = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        for row in sheet_root.findall(".//a:row", ns):
            values: list[str] = []
            for cell in row.findall("a:c", ns):
                value_node = cell.find("a:v", ns)
                if value_node is None:
                    values.append("")
                    continue
                if cell.get("t") == "s" and shared_strings:
                    values.append(shared_strings[int(value_node.text)])
                else:
                    values.append(value_node.text or "")
            if len(values) < 2:
                continue
            symbol = str(values[0]).strip()
            if not symbol:
                continue
            try:
                out[symbol] = float(values[1])
            except (TypeError, ValueError):
                continue
    return out


def _norm_symbol(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", value or "").upper()


def resolve_cost_per_contract(symbol: str, slippage_by_symbol: dict[str, float]) -> float | None:
    if not slippage_by_symbol:
        return None
    normalized = {_norm_symbol(k): float(v) for k, v in slippage_by_symbol.items()}
    for key in [symbol, f"@{symbol}", symbol.replace("@", "")]:
        if key in slippage_by_symbol:
            return float(slippage_by_symbol[key])
        nk = _norm_symbol(key)
        if nk in normalized:
            return float(normalized[nk])
    return None


def _validate_ohlc(ohlc: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close"}
    missing = required.difference(ohlc.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    if not isinstance(ohlc.index, pd.DatetimeIndex):
        raise TypeError("OHLC index must be DatetimeIndex.")
    frame = ohlc.copy().sort_index()
    frame.index = pd.to_datetime(frame.index)
    for col in ["open", "high", "low", "close"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    return frame


def _to_str_series(series: pd.Series, default: str) -> pd.Series:
    out = series.astype(str).str.strip().str.lower()
    out = out.replace({"nan": default, "none": default, "": default})
    return out.fillna(default)


def _prepare_signals(signals: pd.DataFrame, index: pd.DatetimeIndex, config: EngineConfig) -> pd.DataFrame:
    sig = signals.copy().reindex(index)

    # New universal schema.
    needed = [
        "entry_side",
        "entry_type",
        "qty",
        "entry_price",
        "entry_stop_price",
        "entry_limit_price",
        "exit_signal",
        "exit_type",
        "exit_price",
        "exit_limit_price_long",
        "exit_limit_price_short",
        "exit_stop_price_long",
        "exit_stop_price_short",
        "stop_type",
        "stop_value",
        "target_type",
        "target_value",
    ]
    for col in needed:
        if col not in sig.columns:
            sig[col] = np.nan

    # Backward compatibility: map legacy directional signals when entry_side absent.
    has_entry_side = pd.to_numeric(sig["entry_side"], errors="coerce").notna()
    if not has_entry_side.any():
        for col in ["long_entry_signal", "short_entry_signal", "long_qty", "short_qty"]:
            if col not in sig.columns:
                sig[col] = 0.0 if "signal" in col else 1.0
        le = pd.to_numeric(sig["long_entry_signal"], errors="coerce").fillna(0.0).clip(0, 1)
        se = pd.to_numeric(sig["short_entry_signal"], errors="coerce").fillna(0.0).clip(0, 1)
        sig["entry_side"] = np.where((le == 1) & (se != 1), 1, np.where((se == 1) & (le != 1), -1, 0))
        long_qty = pd.to_numeric(sig["long_qty"], errors="coerce").fillna(1.0)
        short_qty = pd.to_numeric(sig["short_qty"], errors="coerce").fillna(1.0)
        sig["qty"] = np.where(sig["entry_side"] == 1, long_qty, np.where(sig["entry_side"] == -1, short_qty, np.nan))
        if "long_exit_signal" in sig.columns or "short_exit_signal" in sig.columns:
            lx = pd.to_numeric(sig.get("long_exit_signal", 0), errors="coerce").fillna(0.0).clip(0, 1)
            sx = pd.to_numeric(sig.get("short_exit_signal", 0), errors="coerce").fillna(0.0).clip(0, 1)
            sig["exit_signal"] = np.where((lx == 1) | (sx == 1), 1, 0)
        if "stop_loss_long" in sig.columns:
            sig["stop_type"] = np.where(pd.to_numeric(sig["stop_loss_long"], errors="coerce").notna(), "price", sig["stop_type"])
            sig["stop_value"] = np.where(sig["entry_side"] == 1, sig["stop_loss_long"], sig["stop_value"])
        if "stop_loss_short" in sig.columns:
            sig["stop_type"] = np.where(pd.to_numeric(sig["stop_loss_short"], errors="coerce").notna(), "price", sig["stop_type"])
            sig["stop_value"] = np.where(sig["entry_side"] == -1, sig["stop_loss_short"], sig["stop_value"])
        if "take_profit_long" in sig.columns:
            sig["target_type"] = np.where(pd.to_numeric(sig["take_profit_long"], errors="coerce").notna(), "price", sig["target_type"])
            sig["target_value"] = np.where(sig["entry_side"] == 1, sig["take_profit_long"], sig["target_value"])
        if "take_profit_short" in sig.columns:
            sig["target_type"] = np.where(pd.to_numeric(sig["take_profit_short"], errors="coerce").notna(), "price", sig["target_type"])
            sig["target_value"] = np.where(sig["entry_side"] == -1, sig["take_profit_short"], sig["target_value"])

    sig["entry_side"] = pd.to_numeric(sig["entry_side"], errors="coerce").fillna(0.0).clip(-1, 1).astype(int)
    sig["qty"] = pd.to_numeric(sig["qty"], errors="coerce").fillna(1.0)
    sig["qty"] = np.maximum(1.0, np.rint(sig["qty"]))
    sig["entry_type"] = _to_str_series(sig["entry_type"], default=config.default_entry_type)
    sig["exit_signal"] = pd.to_numeric(sig["exit_signal"], errors="coerce").fillna(0.0).clip(0, 1).astype(int)
    sig["exit_type"] = _to_str_series(sig["exit_type"], default=config.default_exit_type)
    sig["stop_type"] = _to_str_series(sig["stop_type"], default="none")
    sig["target_type"] = _to_str_series(sig["target_type"], default="none")

    for col in [
        "entry_price",
        "entry_stop_price",
        "entry_limit_price",
        "exit_price",
        "exit_limit_price_long",
        "exit_limit_price_short",
        "exit_stop_price_long",
        "exit_stop_price_short",
        "stop_value",
        "target_value",
    ]:
        sig[col] = pd.to_numeric(sig[col], errors="coerce")
    return sig


def _signed_qty(side: int, qty: float) -> float:
    return abs(float(qty)) if side > 0 else -abs(float(qty))


def _fill_price_limit(side: int, price: float, open_p: float, allow_price_improvement: bool = False) -> float:
    if not allow_price_improvement:
        return float(price)
    if side > 0:
        return float(min(open_p, price))
    return float(max(open_p, price))


def _fill_price_stop(side: int, price: float, open_p: float) -> float:
    if side > 0:
        return float(max(open_p, price))
    return float(min(open_p, price))


def _round_price_to_tick(price: float, tick_size: float | None) -> float:
    if tick_size is None:
        return float(price)
    t = float(tick_size)
    if t <= 0.0:
        return float(price)
    # Global policy: floor to tick, independent of side and strategy. Nudge by
    # one ULP so an already-aligned decimal tick survives repeated snapping.
    return float(np.floor(np.nextafter(float(price) / t, np.inf)) * t)


def _round_price_to_tick_directional(price: float, tick_size: float | None, *, side: int) -> float:
    """Compatibility wrapper; policy is global floor-to-tick for either side."""
    return _round_price_to_tick(price, tick_size)


def _entry_triggered(side: int, entry_type: str, row: pd.Series, cfg_row: pd.Series) -> tuple[bool, float | None]:
    open_p, high_p, low_p = float(row["open"]), float(row["high"]), float(row["low"])
    if entry_type == "limit":
        p = cfg_row["entry_price"]
        if pd.isna(p):
            return False, None
        if side > 0 and low_p <= p:
            return True, _fill_price_limit(side, float(p), open_p, allow_price_improvement=False)
        if side < 0 and high_p >= p:
            return True, _fill_price_limit(side, float(p), open_p, allow_price_improvement=False)
        return False, None
    if entry_type == "stop":
        p = cfg_row["entry_price"]
        if pd.isna(p):
            return False, None
        if side > 0 and high_p >= p:
            return True, _fill_price_stop(side, float(p), open_p)
        if side < 0 and low_p <= p:
            return True, _fill_price_stop(side, float(p), open_p)
        return False, None
    if entry_type == "stop_limit":
        # Handled via persistent resting stop-limit state machine in main loop.
        return False, None
    return False, None


def _resolve_risk_price(
    *,
    side: int,
    entry_price: float,
    qty: float,
    stop_type: str,
    stop_value: float | None,
    target_type: str,
    target_value: float | None,
    bpv: float,
    trail_anchor: float | None,
    tick_size: float | None = None,
) -> tuple[float | None, float | None]:
    stop_price: float | None = None
    target_price: float | None = None
    q = max(1.0, abs(float(qty)))
    if stop_type == "price" and stop_value is not None:
        stop_price = float(stop_value)
    elif stop_type == "dollar" and stop_value is not None:
        dist = float(stop_value) / (bpv * q)
        stop_price = float(entry_price - dist) if side > 0 else float(entry_price + dist)
    elif stop_type == "dollar_per_contract" and stop_value is not None:
        dist = float(stop_value) / bpv
        stop_price = float(entry_price - dist) if side > 0 else float(entry_price + dist)
    elif stop_type == "trailing_price" and stop_value is not None and trail_anchor is not None:
        stop_price = float(trail_anchor - float(stop_value)) if side > 0 else float(trail_anchor + float(stop_value))
    elif stop_type == "trailing_dollar" and stop_value is not None and trail_anchor is not None:
        dist = float(stop_value) / (bpv * q)
        stop_price = float(trail_anchor - dist) if side > 0 else float(trail_anchor + dist)

    if target_type == "price" and target_value is not None:
        target_price = float(target_value)
    elif target_type == "dollar" and target_value is not None:
        dist = float(target_value) / (bpv * q)
        target_price = float(entry_price + dist) if side > 0 else float(entry_price - dist)
    # Keep raw trigger levels for hit checks.
    # Tick alignment is applied to executed fill price, not trigger threshold.
    return stop_price, target_price


def _candidate_hit(side: int, candidate_type: str, level: float, low_p: float, high_p: float) -> bool:
    if candidate_type == "favorable":
        return (high_p >= level) if side > 0 else (low_p <= level)
    return (low_p <= level) if side > 0 else (high_p >= level)


def _resolve_intrabar_exit(
    *,
    side: int,
    open_p: float,
    high_p: float,
    low_p: float,
    stop_price: float | None,
    target_price: float | None,
    exit_type: str,
    exit_price: float | None,
    extra_limit_price: float | None,
    extra_stop_price: float | None,
    bar_path: BarPath,
    limit_orders_price_improvement: bool,
    tick_size: float | None,
) -> tuple[float | None, str | None]:
    candidates: list[tuple[str, str, float]] = []
    if stop_price is not None:
        candidates.append(("STOP", "adverse", float(stop_price)))
    if target_price is not None:
        candidates.append(("TARGET", "favorable", float(target_price)))
    if exit_type == "limit" and exit_price is not None:
        candidates.append(("EXIT_LIMIT", "favorable", float(exit_price)))
    if exit_type == "stop" and exit_price is not None:
        candidates.append(("EXIT_STOP", "adverse", float(exit_price)))
    if extra_limit_price is not None:
        candidates.append(("EXIT_LIMIT_DYN", "favorable", float(extra_limit_price)))
    if extra_stop_price is not None:
        candidates.append(("EXIT_STOP_DYN", "adverse", float(extra_stop_price)))

    hit = [(name, ctype, lvl) for (name, ctype, lvl) in candidates if _candidate_hit(side, ctype, lvl, low_p, high_p)]
    if not hit:
        return None, None

    effective_path = bar_path
    if bar_path == "ADAPTIVE_OPEN_DISTANCE":
        high_dist = abs(float(high_p) - float(open_p))
        low_dist = abs(float(open_p) - float(low_p))
        if high_dist <= low_dist:
            effective_path = "O-H-L-C"
        else:
            effective_path = "O-L-H-C"

    if side > 0:
        order_groups = ["favorable", "adverse"] if effective_path == "O-H-L-C" else ["adverse", "favorable"]
    else:
        order_groups = ["adverse", "favorable"] if effective_path == "O-H-L-C" else ["favorable", "adverse"]

    priority = {"STOP": 0, "TARGET": 1, "EXIT_STOP_DYN": 2, "EXIT_LIMIT_DYN": 3, "EXIT_STOP": 4, "EXIT_LIMIT": 5}
    chosen = None
    for grp in order_groups:
        grp_hits = [x for x in hit if x[1] == grp]
        if grp_hits:
            grp_hits = sorted(grp_hits, key=lambda x: priority.get(x[0], 99))
            chosen = grp_hits[0]
            break
    if chosen is None:
        return None, None
    name, ctype, level = chosen
    if ctype == "favorable":
        px = _fill_price_limit(
            -side,
            level,
            open_p,
            allow_price_improvement=bool(limit_orders_price_improvement),
        )  # exit side opposite entry
    else:
        px = _fill_price_stop(-side, level, open_p)
    px = _round_price_to_tick(float(px), tick_size)
    return float(px), name


def run_signal_engine(*, ohlc: pd.DataFrame, signals: pd.DataFrame, config: EngineConfig) -> EngineResult:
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

        # Persistent resting entries (limit/stop/stop_limit) when flat.
        if is_active_bar and position == 0 and resting_entry is not None:
            r_side = int(resting_entry["side"])
            r_type = str(resting_entry["entry_type"])
            if r_type == "limit":
                p = float(resting_entry["entry_price"])
                hit = (low_p <= p) if r_side > 0 else (high_p >= p)
                if hit:
                    px = _fill_price_limit(
                        r_side,
                        p,
                        open_p,
                        allow_price_improvement=bool(config.limit_orders_price_improvement),
                    )
                    fill(ts, r_side, resting_entry["qty"], px, "ENTRY")
                    entry_price = float(px)
                    stop_type = resting_entry["stop_type"]
                    stop_value = resting_entry["stop_value"]
                    target_type = resting_entry["target_type"]
                    target_value = resting_entry["target_value"]
                    trail_anchor = float(px)
                    resting_entry = None
            elif r_type == "stop":
                p = float(resting_entry["entry_price"])
                hit = (high_p >= p) if r_side > 0 else (low_p <= p)
                if hit:
                    px = _fill_price_stop(r_side, p, open_p)
                    fill(ts, r_side, resting_entry["qty"], px, "ENTRY")
                    entry_price = float(px)
                    stop_type = resting_entry["stop_type"]
                    stop_value = resting_entry["stop_value"]
                    target_type = resting_entry["target_type"]
                    target_value = resting_entry["target_value"]
                    trail_anchor = float(px)
                    resting_entry = None
            elif r_type == "stop_limit":
                stop_p = float(resting_entry["entry_stop_price"])
                lim_p = float(resting_entry["entry_limit_price"])
                armed = bool(resting_entry.get("armed", False))
                if not armed:
                    armed = (high_p >= stop_p) if r_side > 0 else (low_p <= stop_p)
                    resting_entry["armed"] = armed
                if armed:
                    lim_hit = (low_p <= lim_p) if r_side > 0 else (high_p >= lim_p)
                    if lim_hit:
                        px = _fill_price_limit(
                            r_side,
                            lim_p,
                            open_p,
                            allow_price_improvement=bool(config.limit_orders_price_improvement),
                        )
                        fill(ts, r_side, resting_entry["qty"], px, "ENTRY")
                        entry_price = float(px)
                        stop_type = resting_entry["stop_type"]
                        stop_value = resting_entry["stop_value"]
                        target_type = resting_entry["target_type"]
                        target_value = resting_entry["target_value"]
                        trail_anchor = float(px)
                        resting_entry = None

        # Position-side exits.
        if is_active_bar and position != 0:
            # Allow strategy-level dynamic risk refresh while position is open.
            # Explicit "none" must clear previously active protections.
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

        # Signal exit after intrabar checks.
        if is_active_bar and position != 0 and exit_signal_i == 1:
            et = exit_type_i
            if et == "mkt_close":
                fill(ts, -1 if position > 0 else 1, abs(position), close_p, "EXIT_SIGNAL")
                flat_position()
                exited_this_bar = True
            elif et == "mkt_next_open":
                pending_next_open = {"action": "EXIT"}

        # New entries (or reversals).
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
                        hit = False
                        px: float | None = None
                        if etype == "limit" and not np.isnan(entry_price_i):
                            if desired_side > 0 and low_p <= entry_price_i:
                                hit = True
                                px = _fill_price_limit(
                                    desired_side,
                                    entry_price_i,
                                    open_p,
                                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                                )
                            elif desired_side < 0 and high_p >= entry_price_i:
                                hit = True
                                px = _fill_price_limit(
                                    desired_side,
                                    entry_price_i,
                                    open_p,
                                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                                )
                        elif etype == "stop" and not np.isnan(entry_price_i):
                            if desired_side > 0 and high_p >= entry_price_i:
                                hit = True
                                px = _fill_price_stop(desired_side, entry_price_i, open_p)
                            elif desired_side < 0 and low_p <= entry_price_i:
                                hit = True
                                px = _fill_price_stop(desired_side, entry_price_i, open_p)
                        if hit and px is not None:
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
                        hit = False
                        px: float | None = None
                        if etype == "limit" and not np.isnan(entry_price_i):
                            if desired_side > 0 and low_p <= entry_price_i:
                                hit = True
                                px = _fill_price_limit(
                                    desired_side,
                                    entry_price_i,
                                    open_p,
                                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                                )
                            elif desired_side < 0 and high_p >= entry_price_i:
                                hit = True
                                px = _fill_price_limit(
                                    desired_side,
                                    entry_price_i,
                                    open_p,
                                    allow_price_improvement=bool(config.limit_orders_price_improvement),
                                )
                        elif etype == "stop" and not np.isnan(entry_price_i):
                            if desired_side > 0 and high_p >= entry_price_i:
                                hit = True
                                px = _fill_price_stop(desired_side, entry_price_i, open_p)
                            elif desired_side < 0 and low_p <= entry_price_i:
                                hit = True
                                px = _fill_price_stop(desired_side, entry_price_i, open_p)
                        if hit and px is not None:
                            fill(ts, -current_side, abs(position), px, "EXIT_REV")
                            fill(ts, desired_side, signal_qty, px, "ENTRY_REV")
                            entry_price = float(px)
                            stop_type = stop_type_i
                            stop_value = stop_value_i
                            target_type = target_type_i
                            target_value = target_value_i
                            trail_anchor = float(px)

        # Update trailing anchor for next bar only (no lookahead).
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
    }
    return EngineResult(bars=bars_df, trades=trades_df, daily_pnl=daily_pnl, summary=summary)
