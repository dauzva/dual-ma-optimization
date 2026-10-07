from __future__ import annotations

"""Dual-MA optimization entry point."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    from concurrent.futures.process import BrokenProcessPool
except Exception:  # pragma: no cover
    BrokenProcessPool = RuntimeError  # type: ignore[assignment]
import json
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys

import pandas as pd

from alib.deap_optimizer import DeapOptimizationConfig, ParameterSpec, optimize_strategy_parameters
from alib.strategy_runner import RunConfig, validate_strategy_causality
from optimize_single_symbol import save_progress_chart

_DISALLOWED_OPT_KEYS = {"stop_type", "stop_value", "target_type", "target_value"}


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        try:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except OSError:
            pass


def _strategy_token(strategy_fn: str) -> str:
    return strategy_fn.rsplit(".", maxsplit=1)[-1].replace("_", "")


def _barsize_from_data_dir(data_dir: str | Path) -> str:
    digits = "".join(ch for ch in Path(data_dir).name if ch.isdigit())
    return digits or "UNKNOWN"


def _build_run_name(args: argparse.Namespace) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    strategy = _strategy_token(_resolve_strategy_function(args))
    barsize = _barsize_from_data_dir(args.data_dir)
    lib_tag = "lib1" if bool(getattr(args, "use_lookinsidebar", False)) else "lib0"
    return (
        f"optimization_{ts}_{strategy}_allSymbols_{barsize}_"
        f"pop{args.population_size}_gen{args.generations}_seed{args.seed}_{lib_tag}"
    )


def _safe_symbol_token(name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    token = token.strip("._")
    return token or "UNKNOWN"


def _create_run_overview_notebook(run_dir: Path) -> Path | None:
    template = Path("notebooks/post_optimization_overview.ipynb")
    if not template.exists():
        return None
    target = run_dir / "post_optimization_overview.ipynb"
    shutil.copyfile(template, target)
    text = target.read_text(encoding="utf-8")
    text = text.replace("REPLACE_WITH_RUN_FOLDER_NAME", run_dir.name)
    nb = json.loads(text)
    completion_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# BIG completeness check: did optimization finish for all symbols / dir modes?\n",
            "summary_path = RUN_DIR / 'run_summary.csv'\n",
            "if not summary_path.exists():\n",
            "    summary_path = RUN_DIR / 'all_symbols_run_summary.csv'\n",
            "\n",
            "print('\\n' + '=' * 96)\n",
            "print('OPTIMIZATION COMPLETENESS CHECK')\n",
            "if not summary_path.exists():\n",
            "    print('STATUS: FAIL (summary csv missing)')\n",
            "    print('=' * 96 + '\\n')\n",
            "else:\n",
            "    summary = pd.read_csv(summary_path)\n",
            "    if summary.empty:\n",
            "        print('STATUS: FAIL (summary csv is empty)')\n",
            "        print(f'summary_path: {summary_path}')\n",
            "        print('=' * 96 + '\\n')\n",
            "    else:\n",
            "        has_dat = 'dat' in summary.columns\n",
            "        has_dir = 'dir_run' in summary.columns\n",
            "        has_error = 'error' in summary.columns\n",
            "        rows_total = int(len(summary))\n",
            "        symbols_unique = int(summary['dat'].astype(str).nunique()) if has_dat else rows_total\n",
            "        errors = int((summary['error'].astype(str).str.strip() != '').sum()) if has_error else 0\n",
            "\n",
            "        if has_dir:\n",
            "            dirs = [str(x) for x in sorted(summary['dir_run'].dropna().astype(str).unique().tolist())]\n",
            "            dir_variants = max(1, len(dirs))\n",
            "            expected_rows = int(symbols_unique * dir_variants)\n",
            "            dup = int(summary.duplicated(subset=['dir_run', 'dat']).sum()) if has_dat else 0\n",
            "            g_rows = summary.groupby('dir_run').size().to_dict()\n",
            "            g_syms = (summary.groupby('dir_run')['dat'].nunique().to_dict() if has_dat else {})\n",
            "            per_dir_full = all(int(g_syms.get(d, 0)) == symbols_unique for d in dirs)\n",
            "            status_ok = (errors == 0 and rows_total == expected_rows and dup == 0 and per_dir_full)\n",
            "        else:\n",
            "            dir_variants = 1\n",
            "            expected_rows = int(symbols_unique)\n",
            "            dup = int(summary.duplicated(subset=['dat']).sum()) if has_dat else 0\n",
            "            status_ok = (errors == 0 and rows_total == expected_rows and dup == 0)\n",
            "            dirs = []\n",
            "            g_rows = {}\n",
            "            g_syms = {}\n",
            "\n",
            "        print(f\"STATUS: {'PASS' if status_ok else 'FAIL'}\")\n",
            "        print(f'symbols_unique: {symbols_unique}')\n",
            "        print(f'dir_variants: {dir_variants}')\n",
            "        print(f'expected_rows: {expected_rows}')\n",
            "        print(f'actual_rows: {rows_total}')\n",
            "        print(f'errors: {errors}')\n",
            "        print(f'duplicate_rows: {dup}')\n",
            "        if dirs:\n",
            "            print('per-dir coverage:')\n",
            "            for d in dirs:\n",
            "                print(f\"  {d}: symbols={int(g_syms.get(d, 0))}/{symbols_unique}, rows={int(g_rows.get(d, 0))}\")\n",
            "        print(f'summary_path: {summary_path}')\n",
            "        print('=' * 96 + '\\n')\n",
        ],
    }
    cells = nb.get("cells", [])
    insert_at = 1 if len(cells) >= 1 else 0
    for idx, cell in enumerate(cells):
        source = "".join(cell.get("source", []))
        if "RUN_DIR =" in source:
            insert_at = idx + 1
            break
    cells.insert(insert_at, completion_cell)
    nb["cells"] = cells
    target.write_text(json.dumps(nb, ensure_ascii=True, indent=1), encoding="utf-8")
    return target


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run optimizer across all symbol dat files.")
    p.add_argument("--data-dir", default="data/1440min")
    p.add_argument("--pattern", default="*.dat")
    p.add_argument("--strategy", choices=["dual_ma_cross"], required=True)
    p.add_argument("--slippage-xlsx", default="data/slippage.xlsx")
    p.add_argument("--base-params-json", default="{}")
    p.add_argument(
        "--param-specs-json",
        required=True,
        help="JSON array of ParameterSpec objects, e.g. "
             "'[{\"name\":\"lookback\",\"lower\":5,\"upper\":120,\"kind\":\"int\"}]'",
    )
    p.add_argument("--output-pkl", default="")
    p.add_argument("--progress-pkl", default="")
    p.add_argument("--summary-csv", default="")
    p.add_argument("--progress-chart", default="")
    p.add_argument("--output-root", default="outputs/optimization_runs")
    p.add_argument("--run-name", default="")
    p.add_argument("--population-size", type=int, default=150)
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--crossover-rate", type=float, default=0.8)
    p.add_argument("--mutation-rate", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--train-end", default="2020-01-01")
    p.add_argument("--min-train-trades", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--symbol-jobs", type=int, default=1, help="Parallel workers across symbols (process-based).")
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
             "Default: inferred from each dat path.",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing per-symbol artifacts in the same run folder (default: on).",
    )
    p.add_argument("--use-lookinsidebar", action="store_true")
    p.add_argument(
        "--lookinsidebar-minute-data-dir",
        default="",
        help="Optional minute data dir for lookinsidebar (default: sibling data/1min inferred from each dat path).",
    )
    p.add_argument("--clean-output", action="store_true")
    p.add_argument("--validate-causality", action="store_true")
    return p.parse_args()


def _resolve_strategy_function(args: argparse.Namespace) -> str:
    if str(args.strategy).strip().lower() != "dual_ma_cross":
        raise ValueError("This distribution supports only dual_ma_cross.")
    return 'strategies.DualMACross.generateDualMACrossSignals'


def _run_one_symbol(
    *,
    dat_path: str,
    strategy_function: str,
    base_params: dict[str, object],
    run_tmp_dir: str,
    slippage_xlsx: str | None,
    validate_causality: bool,
    use_lookinsidebar: bool,
    lookinsidebar_minute_data_dir: str | None,
    specs: list[ParameterSpec],
    opt_cfg: DeapOptimizationConfig,
) -> dict[str, object]:
    dat = Path(dat_path)
    try:
        run_cfg = RunConfig(
            dat_path=dat,
            strategy_function=strategy_function,
            strategy_params=base_params,
            output_dir=Path(run_tmp_dir),
            slippage_xlsx=Path(slippage_xlsx) if slippage_xlsx else None,
            use_lookinsidebar=bool(use_lookinsidebar),
            lookinsidebar_minute_data_dir=(
                Path(lookinsidebar_minute_data_dir) if lookinsidebar_minute_data_dir else None
            ),
            output_mode="daily_pnl",
        )
        if validate_causality:
            ok, msg = validate_strategy_causality(run_cfg)
            if not ok:
                raise ValueError(f"Strategy causality check failed: {msg}")
        results, panel, progress = optimize_strategy_parameters(
            base_run_config=run_cfg,
            parameter_specs=specs,
            optimization_config=opt_cfg,
        )
        return {
            "dat": dat.name,
            "dat_path": str(dat),
            "evaluated": int(len(results)),
            "kept": int(panel.shape[1]),
            "sid_cols": int(panel.shape[1]),
            "panel": panel,
            "progress": progress,
            "error": "",
        }
    except Exception as exc:
        return {
            "dat": dat.name,
            "dat_path": str(dat),
            "evaluated": 0,
            "kept": 0,
            "sid_cols": 0,
            "panel": pd.DataFrame(),
            "progress": pd.DataFrame(),
            "error": str(exc),
        }


def _run_symbol_with_retries(
    *,
    task: dict[str, object],
    max_attempts: int = 3,
    first_result: dict[str, object] | None = None,
    first_error: Exception | None = None,
) -> dict[str, object]:
    dat_name = Path(str(task.get("dat_path", "UNKNOWN"))).name
    errors: list[str] = []
    attempt = 1

    if first_result is not None or first_error is not None:
        if first_error is not None:
            errors.append(f"attempt 1 exception: {first_error}")
        else:
            first_err = str(first_result.get("error", "")) if first_result is not None else ""
            if first_err:
                errors.append(f"attempt 1 error: {first_err}")
            else:
                return first_result  # success on first attempt
        attempt = 2

    while attempt <= int(max_attempts):
        _safe_print(f"retry attempt {attempt}/{max_attempts}: {dat_name}")
        res = _run_one_symbol(**task)
        err = str(res.get("error", ""))
        if not err:
            return res
        errors.append(f"attempt {attempt} error: {err}")
        attempt += 1

    joined = " | ".join(errors) if errors else "unknown failure"
    raise RuntimeError(f"symbol {dat_name} failed after {max_attempts} attempts: {joined}")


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
    dat_files = sorted(Path(args.data_dir).glob(args.pattern))
    if not dat_files:
        raise FileNotFoundError(f"No files for pattern {args.pattern} in {args.data_dir}")

    run_name = args.run_name or _build_run_name(args)
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    output_pkl = Path(args.output_pkl) if args.output_pkl else run_dir / "all_symbols_daily_pnl.pkl"
    progress_pkl = Path(args.progress_pkl) if args.progress_pkl else run_dir / "global_progress.pkl"
    summary_csv = Path(args.summary_csv) if args.summary_csv else None
    progress_chart = Path(args.progress_chart) if args.progress_chart else None
    panels_dir = run_dir / "symbol_panels"

    if args.clean_output:
        if output_pkl.exists():
            output_pkl.unlink()
        if progress_pkl.exists():
            progress_pkl.unlink()
        if panels_dir.exists():
            shutil.rmtree(panels_dir, ignore_errors=True)

    all_progress = pd.read_pickle(progress_pkl) if progress_pkl.exists() else pd.DataFrame()
    panels_dir.mkdir(parents=True, exist_ok=True)

    symbol_jobs = max(1, int(args.symbol_jobs))
    if symbol_jobs > len(dat_files):
        symbol_jobs = len(dat_files)
    eval_jobs = int(args.n_jobs)
    if symbol_jobs > 1 and eval_jobs > 1:
        _safe_print(
            f"note: symbol-jobs={symbol_jobs} with n-jobs={eval_jobs} would oversubscribe; "
            "forcing per-symbol n-jobs=1"
        )
        eval_jobs = 1

    opt_cfg = DeapOptimizationConfig(
        population_size=args.population_size,
        generations=args.generations,
        crossover_probability=float(args.crossover_rate),
        mutation_probability=float(args.mutation_rate),
        seed=args.seed,
        train_end=args.train_end,
        min_train_trades=args.min_train_trades,
        n_jobs=eval_jobs,
        progress_top_percentile=args.progress_top_pct,
        fitness_metric=str(args.fitness_metric),
        margin_per_contract=float(args.margin_per_contract),
        convert_nonusd_to_usd=bool(args.convert_nonusd_to_usd),
        fx_data_root=Path(args.fx_data_root) if str(args.fx_data_root).strip() else None,
    )

    rows: list[dict[str, object]] = []
    index_map = {str(p): i for i, p in enumerate(dat_files, start=1)}
    panel_artifacts: list[Path] = []
    completed_dat_paths: set[str] = set()

    if bool(args.resume) and not bool(args.clean_output):
        existing_artifacts = sorted(panels_dir.glob("*.pkl"))
        for artifact in existing_artifacts:
            m = re.match(r"^(\d+)_", artifact.name)
            if not m:
                continue
            i = int(m.group(1))
            if i < 1 or i > len(dat_files):
                continue
            dat = dat_files[i - 1]
            sid_cols = 0
            try:
                part = pd.read_pickle(artifact)
                if isinstance(part, pd.DataFrame):
                    sid_cols = int(part.shape[1])
            except Exception:
                sid_cols = 0
            completed_dat_paths.add(str(dat))
            panel_artifacts.append(artifact)
            rows.append(
                {
                    "dat": dat.name,
                    "evaluated": -1,  # resumed from existing artifact
                    "kept": sid_cols,
                    "sid_cols": sid_cols,
                    "error": "",
                }
            )
        if completed_dat_paths:
            _safe_print(
                f"resume: found {len(completed_dat_paths)} completed symbol artifacts in {panels_dir}; "
                "skipping those symbols."
            )

    def _persist_symbol_result(result: dict[str, object]) -> None:
        nonlocal all_progress, rows, panel_artifacts
        dat_name = str(result["dat"])
        i = index_map.get(str(result["dat_path"]), 0)
        _safe_print(f"\n=== [{i}/{len(dat_files)}] {dat_name} ===")
        panel = result.get("panel")
        progress = result.get("progress")
        error = str(result.get("error", ""))
        sid_cols = 0
        if isinstance(panel, pd.DataFrame) and not panel.empty:
            symbol_token = _safe_symbol_token(dat_name)
            panel_path = panels_dir / f"{i:03d}_{symbol_token}.pkl"
            panel.to_pickle(panel_path)
            panel_artifacts.append(panel_path)
            sid_cols = int(panel.shape[1])
        if isinstance(progress, pd.DataFrame) and not progress.empty:
            p = progress.copy()
            p["dat_path"] = str(result["dat_path"])
            all_progress = pd.concat([all_progress, p], ignore_index=True)
        rows.append(
            {
                "dat": dat_name,
                "evaluated": int(result.get("evaluated", 0)),
                "kept": sid_cols,
                "sid_cols": sid_cols,
                "error": error,
            }
        )
        if error:
            _safe_print(f"error: {error}")
        else:
            _safe_print(
                f"completed: evaluated={int(result.get('evaluated', 0))} "
                f"kept={sid_cols} sid_cols={sid_cols}"
            )
        progress_pkl.parent.mkdir(parents=True, exist_ok=True)
        all_progress.to_pickle(progress_pkl)

    def _build_final_panel_from_artifacts() -> pd.DataFrame:
        artifact_paths = sorted(panel_artifacts)
        if not artifact_paths:
            return pd.DataFrame()
        merged = pd.DataFrame()
        total = len(artifact_paths)
        for n, artifact in enumerate(artifact_paths, start=1):
            part = pd.read_pickle(artifact)
            if not isinstance(part, pd.DataFrame) or part.empty:
                try:
                    artifact.unlink(missing_ok=True)
                except Exception:
                    pass
                continue
            merged = pd.concat([merged, part], axis=1)
            merged = merged.loc[:, ~merged.columns.duplicated(keep="last")]
            # Free disk while building final panel to avoid requiring space for both
            # per-symbol artifacts and the final consolidated pickle at once.
            try:
                artifact.unlink(missing_ok=True)
            except Exception:
                pass
            if n == 1 or n == total or n % 5 == 0:
                _safe_print(f"merge panels {n}/{total}: cols={merged.shape[1]} rows={merged.shape[0]}")
        merged = merged.sort_index().fillna(0.0)
        if not merged.empty:
            merged = merged.astype("float32", copy=False)
        return merged

    tasks = [
        {
            "dat_path": str(dat),
            "strategy_function": strategy_function,
            "base_params": base_params,
            "run_tmp_dir": str(run_dir / "tmp"),
            "slippage_xlsx": str(args.slippage_xlsx) if args.slippage_xlsx else None,
            "validate_causality": bool(args.validate_causality),
            "use_lookinsidebar": bool(args.use_lookinsidebar),
            "lookinsidebar_minute_data_dir": (
                str(args.lookinsidebar_minute_data_dir) if str(args.lookinsidebar_minute_data_dir).strip() else None
            ),
            "specs": specs,
            "opt_cfg": opt_cfg,
        }
        for dat in dat_files
        if str(dat) not in completed_dat_paths
    ]

    if not tasks:
        _safe_print("resume: no remaining symbols to run.")

    if symbol_jobs == 1:
        for task in tasks:
            result = _run_symbol_with_retries(task=task, max_attempts=3)
            try:
                _persist_symbol_result(result)
            except Exception as exc:
                dat_name = Path(str(task.get("dat_path", "UNKNOWN"))).name
                raise RuntimeError(f"persist failed for {dat_name}: {exc}") from exc
    else:
        _safe_print(f"running with symbol-jobs={symbol_jobs} (process-based)")
        with ProcessPoolExecutor(max_workers=symbol_jobs) as ex:
            future_to_task = {ex.submit(_run_one_symbol, **task): task for task in tasks}
            processed_futures: set[object] = set()
            pool_broken = False
            for fut in as_completed(list(future_to_task.keys())):
                task = future_to_task[fut]
                processed_futures.add(fut)
                try:
                    result = fut.result()
                    result = _run_symbol_with_retries(task=task, max_attempts=3, first_result=result)
                except Exception as exc:
                    dat_name = Path(str(task.get("dat_path", "UNKNOWN"))).name
                    _safe_print(f"worker failed for {dat_name}: {exc}")
                    # Retry this symbol in-process; if it still fails after max attempts, crash whole optimization.
                    result = _run_symbol_with_retries(task=task, max_attempts=3, first_error=exc)
                    if isinstance(exc, BrokenProcessPool) or "BrokenProcessPool" in str(exc):
                        pool_broken = True
                        _safe_print("process pool broke; remaining symbols will continue sequentially.")
                try:
                    _persist_symbol_result(result)
                except Exception as exc:
                    dat_name = Path(str(task.get("dat_path", "UNKNOWN"))).name
                    raise RuntimeError(f"persist failed for {dat_name}: {exc}") from exc
                if pool_broken:
                    break
            if pool_broken:
                for fut, task in future_to_task.items():
                    if fut in processed_futures:
                        continue
                    dat_name = Path(str(task.get("dat_path", "UNKNOWN"))).name
                    try:
                        fut.cancel()
                    except Exception:
                        pass
                    _safe_print(f"sequential fallback: {dat_name}")
                    result = _run_symbol_with_retries(task=task, max_attempts=3)
                    try:
                        _persist_symbol_result(result)
                    except Exception as exc:
                        raise RuntimeError(f"persist failed for {dat_name}: {exc}") from exc

    _safe_print("\n=== FINAL MERGE ===")
    all_panel = _build_final_panel_from_artifacts()
    if not all_panel.empty:
        est_bytes = int(all_panel.shape[0]) * int(all_panel.shape[1]) * 4
        free_bytes = shutil.disk_usage(output_pkl.parent).free
        # Pickle overhead can vary; require 30% headroom to avoid partial-write failures.
        required_bytes = int(est_bytes * 1.3)
        if free_bytes < required_bytes:
            raise RuntimeError(
                f"Insufficient disk for final panel write. "
                f"required~{required_bytes / (1024 ** 3):.2f} GiB free, "
                f"available~{free_bytes / (1024 ** 3):.2f} GiB."
            )
    output_pkl.parent.mkdir(parents=True, exist_ok=True)
    all_panel.to_pickle(output_pkl)
    try:
        panels_dir.rmdir()
    except Exception:
        pass

    summary = pd.DataFrame(rows)
    if summary_csv is not None:
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_csv, index=False)
    chart_saved = False
    if progress_chart is not None:
        chart_saved = save_progress_chart(progress=all_progress, top_percentile=args.progress_top_pct, output_path=progress_chart)
    nb_path = _create_run_overview_notebook(run_dir)

    _safe_print("\n=== FINAL ===")
    _safe_print(f"symbols_total: {len(dat_files)}")
    _safe_print(f"runs_failed: {int((summary['error'].astype(str) != '').sum()) if not summary.empty else 0}")
    _safe_print(f"saved_sid_columns_total: {all_panel.shape[1]}")
    _safe_print(f"saved_daily_rows_total: {all_panel.shape[0]}")
    _safe_print(f"saved_daily_pkl: {output_pkl}")
    _safe_print(f"saved_progress_rows_total: {len(all_progress)}")
    _safe_print(f"saved_progress_pkl: {progress_pkl}")
    _safe_print(f"saved_progress_chart: {progress_chart if chart_saved else 'NO'}")
    _safe_print(f"saved_run_summary_csv: {summary_csv if summary_csv is not None else 'NO'}")
    _safe_print(f"saved_overview_notebook: {nb_path if nb_path is not None else 'NO (template missing)'}")
    _safe_print(f"run_dir: {run_dir}")


if __name__ == "__main__":
    main()
