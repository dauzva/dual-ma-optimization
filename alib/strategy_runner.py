from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any
import inspect
import re
import threading

import numpy as np
import pandas as pd

from alib.execution_engine import EngineConfig, run_signal_engine, load_slippage_by_symbol, resolve_cost_per_contract
from alib.execution_engine_lookinsidebar import (
    LookInsideBarConfig,
    _load_minute_ohlc_from_dat,
    run_signal_engine_lookinsidebar,
)


_CACHE_LOCK = threading.Lock()
_DAT_CACHE: dict[tuple[str, int, int], tuple[pd.DataFrame, str, float, float]] = {}
_MINUTE_OHLC_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}
_SLIPPAGE_CACHE: dict[tuple[str, int, int], dict[str, float]] = {}


def _cache_put_limited(cache: dict, key, value, *, max_entries: int) -> None:
    cache[key] = value
    while len(cache) > int(max_entries):
        oldest = next(iter(cache))
        cache.pop(oldest, None)


@dataclass(frozen=True)
class RunConfig:
    dat_path: Path
    strategy_function: str = 'strategies.DualMACross.generateDualMACrossSignals'
    strategy_params: dict[str, Any] | None = None
    symbol: str | None = None
    big_point_value: float | None = None
    output_dir: Path = Path("outputs/runs")
    slippage_xlsx: Path | None = Path("data/slippage.xlsx")
    allow_reversal: bool | None = None
    allow_same_bar_reentry_after_exit: bool = True
    bar_path: str = "ADAPTIVE_OPEN_DISTANCE"
    default_entry_type: str = "mkt_next_open"
    default_exit_type: str = "mkt_next_open"
    starting_cash: float = 0.0
    ignore_first_bars: int = 300
    use_lookinsidebar: bool = False
    lookinsidebar_minute_data_dir: Path | None = None
    output_mode: str = "daily_pnl"  # daily_pnl|full
    # Optional chart start trim before strategy/evaluation.
    history_start: str | None = None
    # When True, ignore_first_bars is applied to strategy calculation start
    # (indicator state starts from bar ignore_first_bars+1), not only execution.
    apply_ignore_first_bars_to_strategy: bool = False


def _parse_dat_identity(path: Path) -> tuple[str, str, str]:
    m = re.match(r"A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat$", path.name)
    if not m:
        return "UNKNOWN", "UNKNOWN", "UNKNOWN"
    return m.group(1), m.group(3), m.group(2)


def _file_cache_key(path: Path) -> tuple[str, int, int]:
    p = Path(path).resolve()
    st = p.stat()
    return str(p), int(st.st_mtime_ns), int(st.st_size)


def _load_strategy_callable(path: str):
    if path != 'strategies.DualMACross.generateDualMACrossSignals':
        raise ValueError("This distribution supports only the packaged dual-MA strategy.")
    module_name, fn_name = path.rsplit(".", maxsplit=1)
    module = import_module(module_name)
    fn = getattr(module, fn_name)
    if not callable(fn):
        raise TypeError(f"Strategy function is not callable: {path}")
    return fn


def _prepare_strategy_params(
    strategy_fn,
    params: dict[str, Any],
    *,
    big_point_value: float,
    tick_size: float,
) -> dict[str, Any]:
    out = dict(params)
    sig = inspect.signature(strategy_fn)
    if "big_point_value" not in out and "big_point_value" in sig.parameters:
        out["big_point_value"] = float(big_point_value)
    if "tick_size" not in out and "tick_size" in sig.parameters:
        out["tick_size"] = float(tick_size)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        out.setdefault("big_point_value", float(big_point_value))
        out.setdefault("tick_size", float(tick_size))
    return out


def _load_dat(path: Path):
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _DAT_CACHE.get(key)
    if cached is not None:
        ohlc, symbol, bpv, tick_size = cached
        return ohlc.copy(), symbol, bpv, tick_size

    try:
        import read_ts  # type: ignore
    except Exception as exc:
        raise ImportError(
            "Missing `read_ts` module. Add it to PYTHONPATH or install the package used by your data format."
        ) from exc
    records = read_ts.read_ts_ohlcv_dat(str(path))
    if not records:
        raise ValueError(f"No records loaded from {path}")
    obj = records[0]
    data = obj.data.copy()
    data["datetime"] = pd.to_datetime(data["datetime"])
    data = data.set_index("datetime").sort_index()
    ohlc = data[["open", "high", "low", "close"]].copy()
    symbol = str(getattr(obj, "symbol", "UNKNOWN"))
    bpv_raw = getattr(obj, "big_point_value", None)
    tick_raw = getattr(obj, "tick_size", None)
    if bpv_raw is None:
        raise ValueError(f"Missing big_point_value in data metadata: {path}")
    if tick_raw is None:
        raise ValueError(f"Missing tick_size in data metadata: {path}")
    bpv = float(bpv_raw)
    tick_size = float(tick_raw)
    if bpv <= 0:
        raise ValueError(f"Invalid big_point_value={bpv} in data metadata: {path}")
    if tick_size <= 0:
        raise ValueError(f"Invalid tick_size={tick_size} in data metadata: {path}")
    with _CACHE_LOCK:
        _cache_put_limited(_DAT_CACHE, key, (ohlc.copy(), symbol, bpv, tick_size), max_entries=3)
    return ohlc, symbol, bpv, tick_size


def _load_minute_ohlc_cached(path: Path) -> pd.DataFrame:
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _MINUTE_OHLC_CACHE.get(key)
    if cached is not None:
        return cached
    frame = _load_minute_ohlc_from_dat(path)
    with _CACHE_LOCK:
        _cache_put_limited(_MINUTE_OHLC_CACHE, key, frame, max_entries=2)
    return frame


def _load_slippage_by_symbol_cached(path: Path) -> dict[str, float]:
    if not Path(path).exists():
        return {}
    key = _file_cache_key(path)
    with _CACHE_LOCK:
        cached = _SLIPPAGE_CACHE.get(key)
    if cached is not None:
        return cached
    smap = load_slippage_by_symbol(path)
    with _CACHE_LOCK:
        _cache_put_limited(_SLIPPAGE_CACHE, key, smap, max_entries=2)
    return smap


def _resolve_minute_dat_path(config: RunConfig, symbol: str, session: str) -> Path | None:
    if config.lookinsidebar_minute_data_dir is not None:
        minute_dir = Path(config.lookinsidebar_minute_data_dir)
    else:
        # Default layout: data/{1440min,1min}/A_OHLCV_...dat
        try:
            minute_dir = config.dat_path.parent.parent / "1min"
        except Exception:
            return None
    candidate = minute_dir / f"A_OHLCV_{symbol}_minutes_1_{session}.dat"
    return candidate if candidate.exists() else None


def run_strategy(config: RunConfig) -> dict[str, Any]:
    ohlc, loaded_symbol, loaded_bpv, loaded_tick = _load_dat(config.dat_path)
    if config.history_start is not None and str(config.history_start).strip():
        start_ts = pd.Timestamp(str(config.history_start))
        ohlc = ohlc.loc[ohlc.index >= start_ts]
        if ohlc.empty:
            raise ValueError(f"No bars remain after history_start={start_ts.date()} for {config.dat_path}")
    strategy_ignore_bars = int(max(0, config.ignore_first_bars))
    symbol = config.symbol or loaded_symbol
    bpv = float(config.big_point_value if config.big_point_value is not None else loaded_bpv)
    strategy_fn = _load_strategy_callable(config.strategy_function)
    params = _prepare_strategy_params(
        strategy_fn,
        dict(config.strategy_params or {}),
        big_point_value=bpv,
        tick_size=float(loaded_tick),
    )
    strategy_path = str(config.strategy_function or "")
    symbol_parsed, session, barsize = _parse_dat_identity(config.dat_path)
    minute_dat_path = _resolve_minute_dat_path(config, symbol, session) if bool(config.use_lookinsidebar) else None
    minute_ohlc = None
    if minute_dat_path is not None:
        try:
            minute_ohlc = _load_minute_ohlc_cached(minute_dat_path)
        except Exception:
            minute_ohlc = None

    engine_ohlc = ohlc
    engine_ignore_first_bars = int(max(0, config.ignore_first_bars))
    signals = strategy_fn(ohlc, **params)

    cost_per_contract = None
    if config.slippage_xlsx is not None:
        smap = _load_slippage_by_symbol_cached(Path(config.slippage_xlsx))
        cost_per_contract = resolve_cost_per_contract(symbol, smap)

    allow_reversal = bool(config.allow_reversal) if config.allow_reversal is not None else True

    engine_cfg = EngineConfig(
        symbol=symbol,
        big_point_value=bpv,
        tick_size=float(loaded_tick),
        bar_path=config.bar_path,  # type: ignore[arg-type]
        allow_reversal=allow_reversal,
        allow_same_bar_reentry_after_exit=bool(config.allow_same_bar_reentry_after_exit),
        default_entry_type=config.default_entry_type,  # type: ignore[arg-type]
        default_exit_type=config.default_exit_type,  # type: ignore[arg-type]
        cost_per_contract=cost_per_contract,
        slippage_xlsx=config.slippage_xlsx,
        starting_cash=float(config.starting_cash),
        ignore_first_bars=engine_ignore_first_bars,
    )

    if bool(config.use_lookinsidebar):
        result = run_signal_engine_lookinsidebar(
            ohlc=engine_ohlc,
            signals=signals,
            config=engine_cfg,
            lookinsidebar=LookInsideBarConfig(
                enabled=minute_dat_path is not None,
                minute_dat_path=None if minute_ohlc is not None else minute_dat_path,
                minute_ohlc=minute_ohlc,
            ),
        )
    else:
        result = run_signal_engine(ohlc=engine_ohlc, signals=signals, config=engine_cfg)

    mode = str(config.output_mode).strip().lower()
    if mode == "full":
        config.output_dir.mkdir(parents=True, exist_ok=True)
        symbol_tag = re.sub(r"[^A-Za-z0-9]+", "", symbol)
        result.bars.to_csv(config.output_dir / f"bars_{symbol_tag}.csv")
        result.trades.to_csv(config.output_dir / f"trades_{symbol_tag}.csv")
        result.daily_pnl.to_csv(config.output_dir / f"daily_pnl_{symbol_tag}.csv")

    summary = dict(result.summary)
    summary.update(
        {
            "dat_path": str(config.dat_path),
            "history_start": str(config.history_start) if config.history_start is not None else "",
            "apply_ignore_first_bars_to_strategy": bool(config.apply_ignore_first_bars_to_strategy),
            "symbol_parsed": symbol_parsed,
            "session": session,
            "barsize": barsize,
            "use_lookinsidebar": bool(config.use_lookinsidebar),
            "lookinsidebar_minute_dat_found": bool(minute_dat_path is not None),
            "strategy_function": config.strategy_function,
            "strategy_params": params,
        }
    )
    return {
        "summary": summary,
        "daily_pnl": result.daily_pnl,
        "trades": result.trades,
        "bars": result.bars,
        "signals": signals,
    }


def validate_strategy_causality(
    config: RunConfig,
    *,
    sample_points: int = 25,
    warmup_bars: int = 100,
) -> tuple[bool, str]:
    ohlc, _, loaded_bpv, loaded_tick = _load_dat(config.dat_path)
    if config.history_start is not None and str(config.history_start).strip():
        start_ts = pd.Timestamp(str(config.history_start))
        ohlc = ohlc.loc[ohlc.index >= start_ts]
        if ohlc.empty:
            return False, f"No bars remain after history_start={start_ts.date()}."
    strategy_ignore_bars = int(max(0, config.ignore_first_bars))
    bpv = float(config.big_point_value if config.big_point_value is not None else loaded_bpv)
    strategy_fn = _load_strategy_callable(config.strategy_function)
    params = _prepare_strategy_params(
        strategy_fn,
        dict(config.strategy_params or {}),
        big_point_value=bpv,
        tick_size=float(loaded_tick),
    )
    full_signals = strategy_fn(ohlc, **params)
    if not isinstance(full_signals, pd.DataFrame):
        return False, "Strategy must return a pandas DataFrame."
    full_sig = full_signals.reindex(ohlc.index)
    n = len(ohlc)
    if n <= warmup_bars + 2:
        return True, "Skipped causality check: dataset too short."

    checkpoints = np.linspace(warmup_bars, n - 2, num=max(2, int(sample_points)), dtype=int)
    check_cols = [
        "entry_side",
        "entry_type",
        "qty",
        "entry_price",
        "entry_stop_price",
        "entry_limit_price",
        "exit_signal",
        "exit_type",
        "exit_price",
        "stop_type",
        "stop_value",
        "target_type",
        "target_value",
    ]
    shared_cols = [c for c in check_cols if c in full_sig.columns]
    if not shared_cols:
        shared_cols = [c for c in full_sig.columns]
    if not shared_cols:
        return False, "Strategy returned an empty signal schema."

    for i in checkpoints:
        ts = ohlc.index[int(i)]
        prefix_ohlc = ohlc.iloc[: int(i) + 1]
        prefix_signals = strategy_fn(prefix_ohlc, **params)
        if not isinstance(prefix_signals, pd.DataFrame):
            return False, f"Prefix evaluation did not return DataFrame at i={int(i)}."
        prefix_sig = prefix_signals.reindex(prefix_ohlc.index)
        for col in shared_cols:
            a = full_sig.at[ts, col] if col in full_sig.columns else np.nan
            b = prefix_sig.at[ts, col] if col in prefix_sig.columns else np.nan
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (float, int, np.floating, np.integer)) or isinstance(b, (float, int, np.floating, np.integer)):
                if not np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12, equal_nan=True):
                    return False, f"Lookahead detected at {ts} col={col}: full={a}, prefix={b}"
            else:
                if str(a) != str(b):
                    return False, f"Lookahead detected at {ts} col={col}: full={a}, prefix={b}"
    return True, f"Causality check passed ({len(checkpoints)} checkpoints)."
