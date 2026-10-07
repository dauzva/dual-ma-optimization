from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from alib.deap_optimizer import DeapOptimizationConfig, ParameterSpec, optimize_strategy_parameters
from alib.strategy_runner import RunConfig, validate_strategy_causality

_DISALLOWED_OPT_KEYS = {"stop_type", "stop_value", "target_type", "target_value"}


def _strategy_token(strategy_fn: str) -> str:
    return strategy_fn.rsplit(".", maxsplit=1)[-1].replace("_", "")


def _parse_dat_identity(dat_path: str | Path) -> tuple[str, str, str]:
    import re
    name = Path(dat_path).name
    m = re.match(r"A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat$", name)
    if not m:
        return "UNKNOWN", "UNKNOWN", "UNKNOWN"
    return m.group(1), m.group(3), m.group(2)


def _build_run_name(args: argparse.Namespace) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    symbol, session, barsize = _parse_dat_identity(args.dat_path)
    strategy = _strategy_token(_resolve_strategy_function(args))
    return f"optimization_{ts}_{strategy}_{symbol}_{barsize}_{session}_pop{args.population_size}_gen{args.generations}_seed{args.seed}"


def save_progress_chart(*, progress: pd.DataFrame, top_percentile: float, output_path: Path) -> bool:
    required = {"generation", "top_percentile_mean_train_sharpe", "top_percentile_mean_test_sharpe"}
    if progress.empty or not required.issubset(set(progress.columns)):
        return False
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False
    grp = (
        progress.groupby("generation", as_index=False)[["top_percentile_mean_train_sharpe", "top_percentile_mean_test_sharpe"]]
        .mean()
        .sort_values("generation")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(grp["generation"], grp["top_percentile_mean_train_sharpe"], label="IS")
    ax.plot(grp["generation"], grp["top_percentile_mean_test_sharpe"], label="OOS")
    ax.set_title(f"Global Top {top_percentile:.1f}% IS vs OOS")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Sharpe")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DEAP optimizer for one symbol dat file.")
    p.add_argument("--dat-path", required=True)
    p.add_argument("--strategy", choices=["dual_ma_cross"], required=True)
    p.add_argument("--base-params-json", default="{}")
    p.add_argument("--param-specs-json", required=True)
    p.add_argument("--slippage-xlsx", default="data/slippage.xlsx")
    p.add_argument("--output-pkl", default="")
    p.add_argument("--progress-pkl", default="")
    p.add_argument("--progress-chart", default="")
    p.add_argument("--output-root", default="outputs/optimization_runs")
    p.add_argument("--run-name", default="")
    p.add_argument("--population-size", type=int, default=40)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--crossover-rate", type=float, default=0.8)
    p.add_argument("--mutation-rate", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-end", default="2020-01-01")
    p.add_argument("--min-train-trades", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--progress-top-pct", type=float, default=10.0)
    p.add_argument(
        "--fitness-metric",
        choices=["return_on_account", "sharpe"],
        default="return_on_account",
        help="Optimizer fitness objective (default: return_on_account, TS-like).",
    )
    p.add_argument(
        "--margin-per-contract",
        type=float,
        default=0.0,
        help="Margin used in ReturnOnAccount denominator: MaxIDD + margin*maxContractsHeld.",
    )
    p.add_argument(
        "--convert-nonusd-to-usd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert non-USD symbol PnL to USD before optimizer scoring/filtering (default: on).",
    )
    p.add_argument(
        "--fx-data-root",
        default="",
        help="Optional data root containing 1min FX files (A_OHLCV_EURUSD_minutes_1.dat, A_OHLCV_GBPUSD_minutes_1.dat). "
             "Default: inferred from dat path.",
    )
    p.add_argument("--validate-causality", action="store_true")
    p.add_argument("--use-lookinsidebar", action="store_true")
    p.add_argument("--lookinsidebar-minute-data-dir", default="")
    return p.parse_args()


def _resolve_strategy_function(args: argparse.Namespace) -> str:
    if str(args.strategy).strip().lower() != "dual_ma_cross":
        raise ValueError("This distribution supports only dual_ma_cross.")
    return 'strategies.DualMACross.generateDualMACrossSignals'


def main() -> None:
    args = parse_args()
    strategy_function = _resolve_strategy_function(args)
    raw_specs = json.loads(args.param_specs_json)
    if not isinstance(raw_specs, list):
        raise TypeError("param-specs-json must be a JSON array.")
    specs = [ParameterSpec(**x) for x in raw_specs]
    if not specs:
        raise ValueError("param-specs-json must contain at least one parameter specification.")
    base_params = json.loads(args.base_params_json)
    if not isinstance(base_params, dict):
        raise TypeError("base-params-json must be a JSON object.")
    base_forbidden = sorted(_DISALLOWED_OPT_KEYS.intersection(set(base_params.keys())))
    if base_forbidden:
        raise ValueError(
            "Stop/target parameters are strategy-owned and cannot be set by optimizer base params: "
            + ", ".join(base_forbidden)
        )
    spec_forbidden = sorted({s.name for s in specs if s.name in _DISALLOWED_OPT_KEYS})
    if spec_forbidden:
        raise ValueError(
            "Stop/target parameters are strategy-owned and cannot be optimized: "
            + ", ".join(spec_forbidden)
        )

    run_name = args.run_name or _build_run_name(args)
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_run = RunConfig(
        dat_path=Path(args.dat_path),
        strategy_function=strategy_function,
        strategy_params=base_params,
        output_dir=run_dir / "tmp",
        slippage_xlsx=Path(args.slippage_xlsx) if args.slippage_xlsx else None,
        use_lookinsidebar=bool(args.use_lookinsidebar),
        lookinsidebar_minute_data_dir=(
            Path(args.lookinsidebar_minute_data_dir) if args.lookinsidebar_minute_data_dir else None
        ),
        output_mode="daily_pnl",
    )
    if args.validate_causality:
        ok, msg = validate_strategy_causality(base_run)
        if not ok:
            raise ValueError(f"Strategy causality check failed: {msg}")
        print(msg)

    cfg = DeapOptimizationConfig(
        population_size=args.population_size,
        generations=args.generations,
        crossover_probability=float(args.crossover_rate),
        mutation_probability=float(args.mutation_rate),
        seed=args.seed,
        train_end=args.train_end,
        min_train_trades=args.min_train_trades,
        n_jobs=args.n_jobs,
        progress_top_percentile=args.progress_top_pct,
        fitness_metric=str(args.fitness_metric),
        margin_per_contract=float(args.margin_per_contract),
        convert_nonusd_to_usd=bool(args.convert_nonusd_to_usd),
        fx_data_root=Path(args.fx_data_root) if str(args.fx_data_root).strip() else None,
    )
    results, panel, progress = optimize_strategy_parameters(
        base_run_config=base_run,
        parameter_specs=specs,
        optimization_config=cfg,
    )

    out_pkl = Path(args.output_pkl) if args.output_pkl else run_dir / "daily_pnl_panel.pkl"
    if out_pkl.exists():
        prev = pd.read_pickle(out_pkl)
        merged = pd.concat([prev, panel], axis=1)
        merged = merged.loc[:, ~merged.columns.duplicated(keep="last")].sort_index().fillna(0.0)
    else:
        merged = panel.sort_index().fillna(0.0)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    merged.to_pickle(out_pkl)

    progress_pkl = Path(args.progress_pkl) if args.progress_pkl else run_dir / "global_progress.pkl"
    progress_pkl.parent.mkdir(parents=True, exist_ok=True)
    if progress_pkl.exists():
        prevp = pd.read_pickle(progress_pkl)
        allp = pd.concat([prevp, progress], ignore_index=True)
    else:
        allp = progress
    allp.to_pickle(progress_pkl)

    chart = Path(args.progress_chart) if args.progress_chart else None
    chart_saved = False
    if chart is not None:
        chart_saved = save_progress_chart(progress=allp, top_percentile=args.progress_top_pct, output_path=chart)

    print(f"evaluated_rows: {len(results)}")
    print(f"new_sid_columns: {panel.shape[1]}")
    print(f"saved_sid_columns_total: {merged.shape[1]}")
    print(f"saved_daily_rows_total: {merged.shape[0]}")
    print(f"saved_pickle: {out_pkl}")
    print(f"saved_progress_rows_total: {len(allp)}")
    print(f"saved_progress_pickle: {progress_pkl}")
    print(f"saved_progress_chart: {chart if chart_saved else 'NO'}")
    print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
