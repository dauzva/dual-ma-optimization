from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
import sys

import numpy as np
import pandas as pd
from deap import base, creator, tools

import read_ts
from alib.strategy_runner import RunConfig, run_strategy


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        try:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except OSError:
            pass


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    kind: str = "int"
    decimals: int | None = None


@dataclass(frozen=True)
class DeapOptimizationConfig:
    population_size: int = 40
    generations: int = 12
    crossover_probability: float = 0.8
    mutation_probability: float = 0.1
    tournament_size: int = 3
    seed: int = 7
    train_end: str = "2020-01-01"
    min_train_trades: int = 50
    invalid_fitness: float = -1e9
    n_jobs: int = 1
    progress_top_percentile: float = 10.0
    elitism_count: int = 3
    convert_nonusd_to_usd: bool = True
    fx_data_root: Path | None = None
    fitness_metric: str = "return_on_account"  # return_on_account|sharpe
    margin_per_contract: float = 0.0


def annualized_sharpe_from_daily_pnl(daily_pnl: pd.Series) -> float:
    x = pd.to_numeric(daily_pnl, errors="coerce").fillna(0.0)
    if x.empty:
        return 0.0
    std = float(x.std(ddof=0))
    if std == 0.0:
        return 0.0
    return float((x.mean() / std) * (252.0 ** 0.5))


def _parse_dat_identity(dat_path: Path) -> tuple[str, str, str]:
    m = re.match(r"A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat$", dat_path.name)
    if not m:
        return "UNKNOWN", "UNKNOWN", "UNKNOWN"
    return m.group(1), m.group(3), m.group(2)


def _strategy_token(strategy_fn_path: str) -> str:
    return strategy_fn_path.rsplit(".", maxsplit=1)[-1].replace("_", "")


def _fmt_value_for_sid(v: int | float) -> str:
    if isinstance(v, int):
        return str(v)
    if float(v).is_integer():
        return str(int(v))
    return f"{float(v):.6f}".rstrip("0").rstrip(".")


def _sid_param_items(
    *,
    strategy_token: str,
    base_params: dict[str, Any] | None,
    tuned_params: dict[str, Any],
    parameter_specs: list[ParameterSpec],
) -> list[tuple[str, Any]]:
    merged: dict[str, Any] = {}
    if base_params:
        merged.update(base_params)
    merged.update(tuned_params)

    # Generic fallback: tuned params in spec order, then remaining base-only keys sorted.
    out = [(s.name, merged[s.name]) for s in parameter_specs if s.name in merged]
    seen = {k for k, _ in out}
    for k in sorted(k for k in merged.keys() if k not in seen):
        out.append((k, merged[k]))
    return out


def _ensure_creator_types() -> None:
    if not hasattr(creator, "StrategyFitnessMax"):
        creator.create("StrategyFitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "StrategyIndividual"):
        creator.create("StrategyIndividual", list, fitness=creator.StrategyFitnessMax)


def _decode_individual(individual: list[float], specs: list[ParameterSpec]) -> dict[str, int | float]:
    out: dict[str, int | float] = {}
    for value, spec in zip(individual, specs):
        clipped = min(max(float(value), float(spec.lower)), float(spec.upper))
        if spec.kind == "int":
            out[spec.name] = int(round(clipped))
            continue
        f = float(clipped)
        if spec.decimals is not None and int(spec.decimals) >= 0:
            f = round(f, int(spec.decimals))
            # Keep rounded values inside declared bounds after quantization.
            f = min(max(f, float(spec.lower)), float(spec.upper))
        out[spec.name] = f
    return out


def _count_in_sample_entries(trades: pd.DataFrame, train_end: pd.Timestamp) -> int:
    if trades.empty:
        return 0
    idx = pd.to_datetime(trades.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    in_sample_mask = idx < train_end
    if "reason" not in trades.columns:
        return int(in_sample_mask.sum())
    reasons = trades["reason"].astype(str)
    entry_mask = reasons.isin(["ENTRY", "ENTRY_REV"])
    return int((in_sample_mask & entry_mask).sum())


def _max_intraday_drawdown(equity: pd.Series) -> float:
    eq = pd.to_numeric(equity, errors="coerce").dropna()
    if eq.empty:
        return 0.0
    running_max = eq.cummax()
    dd = running_max - eq
    return float(dd.max()) if len(dd) else 0.0


def _return_on_account(
    *,
    in_sample_bars: pd.DataFrame,
    in_sample_sum: float,
    margin_per_contract: float,
) -> float:
    if in_sample_bars.empty:
        return 0.0
    max_dd = _max_intraday_drawdown(in_sample_bars["equity"] if "equity" in in_sample_bars.columns else pd.Series(dtype=float))
    if "position" in in_sample_bars.columns:
        max_contracts_held = float(pd.to_numeric(in_sample_bars["position"], errors="coerce").abs().max())
    else:
        max_contracts_held = 0.0
    required_account_size = float(max_dd + max(0.0, float(margin_per_contract)) * max_contracts_held)
    if required_account_size <= 0.0:
        return 0.0
    return float(in_sample_sum / required_account_size)


def _symbol_ccy_tz(symbol: str) -> tuple[str, str]:
    sym = str(symbol or "").strip().upper().replace("@", "")
    if sym in {"FDAX", "FESX", "FGBL", "FGBM", "FGBX=105XC"}:
        return "EUR", "Europe/Berlin"
    if sym.startswith("LJ") or sym.startswith("LZ"):
        return "GBP", "Europe/London"
    return "USD", "America/New_York"


def _localize_to_utc(idx_like, tz_name: str) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(idx_like))
    if idx.tz is not None:
        return idx.tz_convert("UTC")
    try:
        return idx.tz_localize(tz_name, ambiguous="infer", nonexistent="shift_forward").tz_convert("UTC")
    except Exception:
        return idx.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")


def _load_fx_close_utc(
    *,
    data_root: Path,
    pair: str,
    cache: dict[tuple[str, str], pd.DataFrame],
    cache_lock: threading.Lock,
) -> pd.DataFrame:
    key = (str(data_root.resolve()), pair)
    with cache_lock:
        cached = cache.get(key)
    if cached is not None:
        return cached

    p = data_root / "1min" / f"A_OHLCV_{pair}_minutes_1.dat"
    if not p.exists():
        raise FileNotFoundError(f"Missing FX data for conversion: {p}")
    md = read_ts.read_ts_ohlcv_dat_one(str(p))
    d = md.data.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d = d.dropna(subset=["datetime"]).copy()
    d = d.set_index("datetime").sort_index()
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.dropna(subset=["close"])
    out = pd.DataFrame(
        {
            "ts_utc": _localize_to_utc(d.index, "America/New_York"),
            "fx_to_usd": d["close"].to_numpy(dtype=float),
        }
    )
    out = out.dropna(subset=["ts_utc", "fx_to_usd"]).sort_values("ts_utc").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"FX series is empty after parsing: {p}")
    with cache_lock:
        cache[key] = out
    return out


def _convert_daily_pnl_to_usd(
    *,
    bars: pd.DataFrame,
    symbol: str,
    data_root: Path,
    fx_cache: dict[tuple[str, str], pd.DataFrame],
    fx_cache_lock: threading.Lock,
) -> pd.Series:
    if bars.empty:
        return pd.Series(dtype=float)
    bar_pnl = pd.to_numeric(bars["bar_pnl"], errors="coerce").fillna(0.0)
    ccy, sym_tz = _symbol_ccy_tz(symbol)
    if ccy == "USD":
        out = bar_pnl.groupby(pd.DatetimeIndex(bars.index).normalize()).sum()
        out.name = "daily_pnl"
        return out

    pair = "EURUSD" if ccy == "EUR" else "GBPUSD"
    fx_df = _load_fx_close_utc(data_root=data_root, pair=pair, cache=fx_cache, cache_lock=fx_cache_lock)
    left = pd.DataFrame(
        {
            "bar_idx": pd.DatetimeIndex(bars.index),
            "bar_pnl_native": bar_pnl.to_numpy(dtype=float),
            "bar_ts_utc": _localize_to_utc(bars.index, sym_tz),
        }
    )
    left = left.dropna(subset=["bar_ts_utc"]).sort_values("bar_ts_utc").reset_index(drop=True)
    merged = pd.merge_asof(left, fx_df, left_on="bar_ts_utc", right_on="ts_utc", direction="backward")
    if merged.empty:
        raise ValueError(f"Failed to join FX conversion series for symbol={symbol} pair={pair}")
    merged["bar_pnl_usd"] = merged["bar_pnl_native"] * merged["fx_to_usd"]
    daily = merged.groupby(pd.DatetimeIndex(merged["bar_idx"]).normalize())["bar_pnl_usd"].sum().sort_index()
    daily.name = "daily_pnl"
    return daily


def optimize_strategy_parameters(
    *,
    base_run_config: RunConfig,
    parameter_specs: list[ParameterSpec],
    optimization_config: DeapOptimizationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _ensure_creator_types()
    rng = random.Random(optimization_config.seed)
    train_end = pd.Timestamp(optimization_config.train_end)
    dat_name = Path(base_run_config.dat_path).name
    symbol, session, barsize = _parse_dat_identity(Path(base_run_config.dat_path))
    strategy_token = _strategy_token(base_run_config.strategy_function)

    toolbox = base.Toolbox()
    toolbox.register("individual", lambda: creator.StrategyIndividual([rng.uniform(s.lower, s.upper) for s in parameter_specs]))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    eval_history: list[dict[str, Any]] = []
    saved_daily_pnls: dict[str, pd.Series] = {}
    cache: dict[tuple[float, ...], tuple[float]] = {}
    lock = threading.Lock()
    fx_cache: dict[tuple[str, str], pd.DataFrame] = {}
    fx_cache_lock = threading.Lock()
    progress_rows: list[dict[str, Any]] = []
    if optimization_config.fx_data_root is not None:
        fx_data_root = Path(optimization_config.fx_data_root)
    else:
        fx_data_root = Path(base_run_config.dat_path).resolve().parents[1]

    def summarize_top_percentile() -> tuple[int, float, float]:
        if not eval_history:
            return 0, 0.0, 0.0
        df = pd.DataFrame(eval_history)
        feasible = df[df["fitness"] > float(optimization_config.invalid_fitness)]
        if feasible.empty:
            return 0, 0.0, 0.0
        top_pct = float(max(0.1, min(100.0, optimization_config.progress_top_percentile)))
        cutoff = float(np.percentile(feasible["fitness"].values, 100.0 - top_pct))
        top = feasible[feasible["fitness"] >= cutoff]
        if top.empty:
            return 0, 0.0, 0.0
        return int(len(top)), float(top["fitness"].mean()), float(top["test_sharpe"].mean())

    def evaluate(individual):
        params = _decode_individual(individual, parameter_specs)
        key = tuple(params[s.name] for s in parameter_specs)
        with lock:
            if key in cache:
                return cache[key]
        run_cfg = RunConfig(
            dat_path=base_run_config.dat_path,
            strategy_function=base_run_config.strategy_function,
            strategy_params={**(base_run_config.strategy_params or {}), **params},
            symbol=base_run_config.symbol,
            big_point_value=base_run_config.big_point_value,
            output_dir=base_run_config.output_dir,
            slippage_xlsx=base_run_config.slippage_xlsx,
            allow_reversal=base_run_config.allow_reversal,
            allow_same_bar_reentry_after_exit=base_run_config.allow_same_bar_reentry_after_exit,
            bar_path=base_run_config.bar_path,
            default_entry_type=base_run_config.default_entry_type,
            default_exit_type=base_run_config.default_exit_type,
            starting_cash=base_run_config.starting_cash,
            ignore_first_bars=base_run_config.ignore_first_bars,
            use_lookinsidebar=base_run_config.use_lookinsidebar,
            lookinsidebar_minute_data_dir=base_run_config.lookinsidebar_minute_data_dir,
            output_mode="daily_pnl",
            history_start=base_run_config.history_start,
            apply_ignore_first_bars_to_strategy=base_run_config.apply_ignore_first_bars_to_strategy,
        )
        result = run_strategy(run_cfg)
        daily_pnl_native = result["daily_pnl"]
        if bool(optimization_config.convert_nonusd_to_usd):
            daily_pnl = _convert_daily_pnl_to_usd(
                bars=result["bars"],
                symbol=str(result["summary"].get("symbol", symbol)),
                data_root=fx_data_root,
                fx_cache=fx_cache,
                fx_cache_lock=fx_cache_lock,
            )
        else:
            daily_pnl = daily_pnl_native
        trades = result["trades"]
        bars = result["bars"]
        in_sample = daily_pnl[daily_pnl.index < train_end]
        out_sample = daily_pnl[daily_pnl.index >= train_end]
        in_sample_sum = float(in_sample.sum()) if not in_sample.empty else 0.0
        train_sharpe = annualized_sharpe_from_daily_pnl(in_sample)
        test_sharpe = annualized_sharpe_from_daily_pnl(out_sample)
        bars_index = pd.to_datetime(bars.index) if not bars.empty else pd.DatetimeIndex([])
        in_sample_bars = bars.loc[bars_index < train_end] if not bars.empty else pd.DataFrame()
        train_return_on_account = _return_on_account(
            in_sample_bars=in_sample_bars,
            in_sample_sum=in_sample_sum,
            margin_per_contract=float(optimization_config.margin_per_contract),
        )
        train_trades = _count_in_sample_entries(trades, train_end)
        metric = str(optimization_config.fitness_metric).strip().lower()
        if metric not in {"sharpe", "return_on_account"}:
            raise ValueError(f"Unsupported fitness_metric={optimization_config.fitness_metric}. Use sharpe|return_on_account.")
        fitness_raw = train_sharpe if metric == "sharpe" else train_return_on_account
        fitness = float(fitness_raw) if train_trades >= int(optimization_config.min_train_trades) else float(optimization_config.invalid_fitness)

        sid_items = _sid_param_items(
            strategy_token=strategy_token,
            base_params=base_run_config.strategy_params,
            tuned_params=params,
            parameter_specs=parameter_specs,
        )
        input_values = ",".join(_fmt_value_for_sid(v) for _, v in sid_items)
        slip = float(result["summary"].get("cost_per_contract", 0.0))
        sid = f"{symbol}_{strategy_token}_{session}_{barsize}_{input_values}_{_fmt_value_for_sid(slip)}"

        if train_trades >= int(optimization_config.min_train_trades) and in_sample_sum > 0.0:
            s = daily_pnl.copy()
            s.name = sid
            saved_daily_pnls[sid] = s

        row = {
            "sid": sid,
            "symbol": symbol,
            "strategy": strategy_token,
            "session": session,
            "barsize": barsize,
            "inputs": input_values,
            "slippage": slip,
            **params,
            "fitness": fitness,
            "train_sharpe": train_sharpe,
            "train_return_on_account": train_return_on_account,
            "test_sharpe": test_sharpe,
            "train_trades": int(train_trades),
            "in_sample_sum": in_sample_sum,
            "daily_rows": int(len(daily_pnl)),
            "convert_nonusd_to_usd": bool(optimization_config.convert_nonusd_to_usd),
            "fitness_metric": metric,
            "margin_per_contract": float(optimization_config.margin_per_contract),
        }
        with lock:
            if key in cache:
                return cache[key]
            eval_history.append(row)
            fit = (fitness,)
            cache[key] = fit
            return fit

    def mutate(ind):
        for i, spec in enumerate(parameter_specs):
            if rng.random() > optimization_config.mutation_probability:
                continue
            span = float(spec.upper - spec.lower)
            step = span * 0.15
            if spec.kind == "int":
                delta = rng.randint(-max(1, int(round(step))), max(1, int(round(step))))
            else:
                delta = rng.uniform(-step, step)
            ind[i] = min(max(float(ind[i]) + float(delta), float(spec.lower)), float(spec.upper))
        return (ind,)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxUniform, indpb=0.5)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=optimization_config.tournament_size)

    def assign_fitness(individuals: list[Any]) -> None:
        if not individuals:
            return
        workers = max(1, int(optimization_config.n_jobs))
        if workers == 1:
            for i in individuals:
                i.fitness.values = toolbox.evaluate(i)
            return
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fits = list(ex.map(toolbox.evaluate, individuals))
        for i, f in zip(individuals, fits):
            i.fitness.values = f

    def generation_stats(pop: list[Any]) -> tuple[float, float, int]:
        vals = [float(i.fitness.values[0]) for i in pop if i.fitness.valid]
        if not vals:
            return 0.0, 0.0, 0
        inv = float(optimization_config.invalid_fitness)
        feasible = [v for v in vals if v > inv]
        avg_feasible = float(np.mean(feasible)) if feasible else float(inv)
        invalid_count = int(len(vals) - len(feasible))
        return float(max(vals)), avg_feasible, invalid_count

    pop = toolbox.population(n=optimization_config.population_size)
    total_gen = int(optimization_config.generations)
    t0 = time.time()
    best_ever = float("-inf")
    assign_fitness(pop)
    best, avg, invalid_count = generation_stats(pop)
    best_ever = max(best_ever, best)
    tc, tis, toos = summarize_top_percentile()
    progress_rows.append(
        {
            "generation": 0,
            "best_fitness": best,
            "best_fitness_ever": best_ever,
            "avg_fitness": avg,
            "avg_fitness_feasible_only": avg,
            "invalid_count": invalid_count,
            "top_percentile": float(optimization_config.progress_top_percentile),
            "top_percentile_mean_fitness": tis,
            "top_percentile_mean_train_sharpe": tis,
            "top_percentile_mean_test_sharpe": toos,
            "top_percentile_count": tc,
            "accepted_sid_count": len(saved_daily_pnls),
            "eval_count": len(eval_history),
            "elapsed_sec": float(time.time() - t0),
            "symbol": symbol,
            "strategy": strategy_token,
            "session": session,
            "barsize": barsize,
        }
    )
    _safe_print(
        f"[{dat_name}] [gen 0/{total_gen}] best={best:.6f} best_ever={best_ever:.6f} avg_feasible={avg:.6f} invalid={invalid_count} top{optimization_config.progress_top_percentile:.1f}%_is={tis:.6f} "
        f"top{optimization_config.progress_top_percentile:.1f}%_oos={toos:.6f} top_count={tc} accepted={len(saved_daily_pnls)} "
        f"evals={len(eval_history)} elapsed={time.time()-t0:.1f}s"
    )

    for gen in range(1, total_gen + 1):
        elite_n = int(max(0, min(len(pop), int(optimization_config.elitism_count))))
        elites = list(map(toolbox.clone, tools.selBest(pop, elite_n))) if elite_n > 0 else []

        offspring = toolbox.select(pop, len(pop) - elite_n)
        offspring = list(map(toolbox.clone, offspring))
        for l, r in zip(offspring[::2], offspring[1::2]):
            if rng.random() < optimization_config.crossover_probability:
                toolbox.mate(l, r)
                del l.fitness.values
                del r.fitness.values
        for m in offspring:
            if rng.random() < optimization_config.mutation_probability:
                toolbox.mutate(m)
                del m.fitness.values
        invalid = [i for i in offspring if not i.fitness.valid]
        assign_fitness(invalid)
        pop[:] = elites + offspring

        best, avg, invalid_count = generation_stats(pop)
        best_ever = max(best_ever, best)
        tc, tis, toos = summarize_top_percentile()
        progress_rows.append(
            {
                "generation": gen,
                "best_fitness": best,
                "best_fitness_ever": best_ever,
                "avg_fitness": avg,
                "avg_fitness_feasible_only": avg,
                "invalid_count": invalid_count,
                "top_percentile": float(optimization_config.progress_top_percentile),
                "top_percentile_mean_fitness": tis,
                "top_percentile_mean_train_sharpe": tis,
                "top_percentile_mean_test_sharpe": toos,
                "top_percentile_count": tc,
                "accepted_sid_count": len(saved_daily_pnls),
                "eval_count": len(eval_history),
                "elapsed_sec": float(time.time() - t0),
                "symbol": symbol,
                "strategy": strategy_token,
                "session": session,
                "barsize": barsize,
            }
        )
        _safe_print(
            f"[{dat_name}] [gen {gen}/{total_gen}] best={best:.6f} best_ever={best_ever:.6f} avg_feasible={avg:.6f} invalid={invalid_count} top{optimization_config.progress_top_percentile:.1f}%_is={tis:.6f} "
            f"top{optimization_config.progress_top_percentile:.1f}%_oos={toos:.6f} top_count={tc} accepted={len(saved_daily_pnls)} "
            f"evals={len(eval_history)} elapsed={time.time()-t0:.1f}s"
        )

    results = pd.DataFrame(eval_history).sort_values("fitness", ascending=False).reset_index(drop=True) if eval_history else pd.DataFrame()
    panel = pd.concat(saved_daily_pnls.values(), axis=1).sort_index().fillna(0.0) if saved_daily_pnls else pd.DataFrame()
    progress = pd.DataFrame(progress_rows)
    return results, panel, progress
