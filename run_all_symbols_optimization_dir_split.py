from __future__ import annotations

import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import zipfile

import pandas as pd

# ===================== USER CONFIG =====================
STRATEGY = "dual_ma_cross"

BASE_PARAMS: dict[str, object] = {
    "poz": -2,
    "qty_atr_period": 50,
    "risk_dollars": 10000.0,
    # Daily SMA crosses execute at the next open. Stop/target distances are
    # signal-bar ATR multiples, fixed until exit; minute bars resolve hit order.
}

PARAM_SPECS: list[dict[str, object]] = [
    {"name": "dir", "lower": 0, "upper": 2, "kind": "int"},
    # Disjoint ranges keep fast_period < slow_period for every candidate.
    {"name": "fast_period", "lower": 5, "upper": 50, "kind": "int"},
    {"name": "slow_period", "lower": 51, "upper": 250, "kind": "int"},
    {"name": "atr_period", "lower": 5, "upper": 50, "kind": "int"},
    {"name": "s", "lower": 0.5, "upper": 5.0, "kind": "float", "decimals": 2},
    {"name": "x", "lower": 0.5, "upper": 10.0, "kind": "float", "decimals": 2},
]

DIR_VALUES: tuple[int, ...] = (0, 1, 2)

DATA_DIR = "data/1440min"
PATTERN = "*.dat"
OUT_OF_SAMPLE_START = "2020-01-01"

POPULATION_SIZE = 500
GENERATIONS = 6
SEED = 77
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
MIN_TRAIN_TRADES = 20
N_JOBS = 1
SYMBOL_JOBS = 13
PROGRESS_TOP_PCT = 10.0
FITNESS_METRIC = "return_on_account"  # "return_on_account" | "sharpe"
MARGIN_PER_CONTRACT = 0.0
CONVERT_NONUSD_TO_USD = False  # EURUSD/GBPUSD 1min files not available; set True once added under data/1min
FX_DATA_ROOT = ""  # empty => infer from each dat path (expects data/1min under root)
USE_LOOKINSIDEBAR = True
LOOKINSIDEBAR_MINUTE_DATA_DIR = "data/1min"

SLIPPAGE_XLSX = ""  # no slippage.xlsx available => zero-cost execution; set to "data/slippage.xlsx" when provided
OUTPUT_ROOT = "outputs/optimization_runs"
RUN_NAME = ""  # empty => auto-generated
CONTINUE_LAST = True

CLEAN_OUTPUT = False
VALIDATE_CAUSALITY = True
DRY_RUN = False

RUN_POST_REVIEW = True
POST_REVIEW_PORTFOLIO_SIZES = "10,15,20,30,50,100"
POST_REVIEW_DAYS_WF = 30
POST_REVIEW_START_DATE = "2004-01-01"
POST_REVIEW_IS_YEARS_BACK = 30
POST_REVIEW_MAX_WORKERS = 15
POST_REVIEW_OUTPUT_PKL = ""
POST_REVIEW_OUTPUT_CSV = ""
POST_REVIEW_SUMMARY_CSV = ""

ARCHIVE_AFTER_POST_REVIEW = True
ARCHIVE_MIN_SIZE_MB = 200
ARCHIVE_PKL_FILENAMES: tuple[str, ...] = (
    "all_symbols_daily_pnl.pkl",
    "walk_forward_portfolios.pkl",
)
# Remove heavy per-dir artifacts once final merged outputs are built.
# Keeps only small per-dir summaries/configs for traceability.
CLEAN_SUBRUN_HEAVY_ARTIFACTS_AFTER_SUCCESS = True
EXPECTED_SYMBOLS_PER_DIR = 55
RUN_CONFIG_FILE = "dir_split_run_config.json"
# =======================================================


def _strategy_token(name: str) -> str:
    return str(name).replace("_", "")


def _barsize_from_data_dir(data_dir: str | Path) -> str:
    digits = "".join(ch for ch in Path(data_dir).name if ch.isdigit())
    return digits or "UNKNOWN"


def _build_master_run_name() -> str:
    if RUN_NAME:
        return RUN_NAME
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    lib_tag = "lib1" if USE_LOOKINSIDEBAR else "lib0"
    return (
        f"optimization_{ts}_{_strategy_token(STRATEGY)}_allSymbols_"
        f"{_barsize_from_data_dir(DATA_DIR)}_pop{POPULATION_SIZE}_gen{GENERATIONS}_seed{SEED}_{lib_tag}_dirsplit"
    )


def _build_run_config_signature() -> dict[str, object]:
    split_specs = [x for x in PARAM_SPECS if str(x.get("name", "")).strip() != "dir"]
    return {
        "strategy": STRATEGY,
        "base_params": BASE_PARAMS,
        "param_specs_wo_dir": split_specs,
        "dir_values": list(int(x) for x in DIR_VALUES),
        "data_dir": DATA_DIR,
        "pattern": PATTERN,
        "oos_start": OUT_OF_SAMPLE_START,
        "population_size": int(POPULATION_SIZE),
        "generations": int(GENERATIONS),
        "seed": int(SEED),
        "crossover_rate": float(CROSSOVER_RATE),
        "mutation_rate": float(MUTATION_RATE),
        "min_train_trades": int(MIN_TRAIN_TRADES),
        # runtime parallelism knobs are intentionally excluded from matching signature
        # so changing worker counts can still continue the same logical run.
        "progress_top_pct": float(PROGRESS_TOP_PCT),
        "fitness_metric": str(FITNESS_METRIC),
        "margin_per_contract": float(MARGIN_PER_CONTRACT),
        "convert_nonusd_to_usd": bool(CONVERT_NONUSD_TO_USD),
        "fx_data_root": str(FX_DATA_ROOT or ""),
        "use_lookinsidebar": bool(USE_LOOKINSIDEBAR),
        "lookinsidebar_minute_data_dir": str(LOOKINSIDEBAR_MINUTE_DATA_DIR or ""),
        "slippage_xlsx": str(SLIPPAGE_XLSX),
        "expected_symbols_per_dir": int(EXPECTED_SYMBOLS_PER_DIR),
    }


def _normalize_run_signature(sig: dict[str, object] | None) -> dict[str, object]:
    src = dict(sig or {})
    defaults = {
        "crossover_rate": 0.8,
        "mutation_rate": 0.1,
        "fitness_metric": "return_on_account",
        "margin_per_contract": 0.0,
        "convert_nonusd_to_usd": True,
        "fx_data_root": "",
    }
    for k, v in defaults.items():
        src.setdefault(k, v)
    # Backward compatibility: older signatures may include runtime-only keys.
    src.pop("n_jobs", None)
    src.pop("symbol_jobs", None)
    return src


def _load_run_config_signature(run_dir: Path) -> dict[str, object] | None:
    p = run_dir / RUN_CONFIG_FILE
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_run_config_signature(run_dir: Path, signature: dict[str, object]) -> None:
    p = run_dir / RUN_CONFIG_FILE
    p.write_text(json.dumps(signature, ensure_ascii=True, indent=2), encoding="utf-8")


def _is_run_finished(run_dir: Path) -> bool:
    if RUN_POST_REVIEW:
        return (run_dir / "walk_forward_portfolios_summary.csv").exists()
    return (run_dir / "all_symbols_daily_pnl.pkl").exists() and (run_dir / "all_symbols_run_summary.csv").exists()


def _find_latest_matching_run(output_root: Path, signature: dict[str, object]) -> Path | None:
    candidates = [p for p in output_root.iterdir() if p.is_dir() and p.name.endswith("_dirsplit")]
    if not candidates:
        return None
    target = _normalize_run_signature(signature)
    for run_dir in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
        old_sig = _normalize_run_signature(_load_run_config_signature(run_dir))
        if old_sig == target:
            return run_dir
    return None


def _subrun_complete(subrun_dir: Path) -> bool:
    panel_path = subrun_dir / "all_symbols_daily_pnl.pkl"
    summary_path = subrun_dir / "all_symbols_run_summary.csv"
    if not panel_path.exists() or not summary_path.exists():
        return False
    try:
        s = pd.read_csv(summary_path)
    except Exception:
        return False
    if s.empty or "error" not in s.columns:
        return False
    err = s["error"].fillna("").astype(str).str.strip().str.lower()
    ok_rows = int(((err == "") | (err == "nan")).sum())
    return ok_rows >= int(EXPECTED_SYMBOLS_PER_DIR)


def _archive_pickle(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if path.suffix.lower() != ".pkl":
        return False, "not_pkl"
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb < float(ARCHIVE_MIN_SIZE_MB):
        return False, f"small({size_mb:.1f}MB)"

    zip_path = path.with_name(path.name + ".zip")
    tmp_zip = zip_path.with_name(zip_path.name + ".tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        zf.write(path, arcname=path.name)

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        info = zf.getinfo(path.name)
        if int(info.file_size) != int(path.stat().st_size):
            tmp_zip.unlink(missing_ok=True)
            raise RuntimeError(f"archive verify failed for {path.name}: size mismatch")
        with zf.open(path.name, "r") as fh:
            _ = fh.read(1024)

    if zip_path.exists():
        zip_path.unlink()
    tmp_zip.rename(zip_path)
    path.unlink()
    return True, f"archived({size_mb:.1f}MB)"


def _cleanup_subrun_heavy_artifacts(subruns_root: Path, dir_values: tuple[int, ...]) -> None:
    removed = 0
    for d in dir_values:
        subrun_dir = subruns_root / f"dir{int(d)}"
        if not subrun_dir.exists():
            continue
        for name in ("all_symbols_daily_pnl.pkl", "global_progress.pkl"):
            p = subrun_dir / name
            if p.exists():
                p.unlink()
                removed += 1
    print(f"Subrun cleanup removed_files={removed}")


def _remove_subrun_notebook(subrun_dir: Path) -> None:
    for name in ("post_optimization_overview.ipynb", "typical_strategy_pnl_charts.ipynb"):
        nb = subrun_dir / name
        if nb.exists():
            nb.unlink()


def _create_final_overview_notebook(run_dir: Path, expected_symbols_per_dir: int, dir_values: tuple[int, ...]) -> Path | None:
    template = Path("notebooks/post_optimization_overview.ipynb")
    if not template.exists():
        return None
    target = run_dir / "post_optimization_overview.ipynb"
    text = template.read_text(encoding="utf-8").replace("REPLACE_WITH_RUN_FOLDER_NAME", run_dir.name)
    nb = json.loads(text)

    expected_rows = int(expected_symbols_per_dir) * int(len(dir_values))
    verify_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# DIR-SPLIT completeness check (expected symbols per dir * 3)\n",
            "summary_path = RUN_DIR / 'all_symbols_run_summary.csv'\n",
            f"EXPECTED_SYMBOLS_PER_DIR = {int(expected_symbols_per_dir)}\n",
            f"EXPECTED_DIR_VALUES = {list(int(x) for x in dir_values)}\n",
            "EXPECTED_TOTAL = EXPECTED_SYMBOLS_PER_DIR * len(EXPECTED_DIR_VALUES)\n",
            "print('\\n' + '=' * 96)\n",
            "print('DIR-SPLIT COMPLETENESS CHECK')\n",
            "if not summary_path.exists():\n",
            "    print('STATUS: FAIL (summary csv missing)')\n",
            "else:\n",
            "    s = pd.read_csv(summary_path)\n",
            "    if s.empty:\n",
            "        print('STATUS: FAIL (summary csv empty)')\n",
            "    else:\n",
            "        missing_cols = [c for c in ['dat', 'dir_run', 'error'] if c not in s.columns]\n",
            "        if missing_cols:\n",
            "            print(f'STATUS: FAIL (missing columns: {missing_cols})')\n",
            "        else:\n",
            "            rows_total = int(len(s))\n",
            "            err = s['error'].fillna('').astype(str).str.strip().str.lower()\n",
            "            errors = int(((err != '') & (err != 'nan')).sum())\n",
            "            symbols_unique = int(s['dat'].astype(str).nunique())\n",
            "            dirs_present = sorted([int(x) for x in s['dir_run'].dropna().astype(int).unique().tolist()])\n",
            "            by_dir = s.groupby('dir_run')['dat'].nunique().to_dict()\n",
            "            per_dir_ok = all(int(by_dir.get(int(d), 0)) == EXPECTED_SYMBOLS_PER_DIR for d in EXPECTED_DIR_VALUES)\n",
            "            rows_ok = rows_total == EXPECTED_TOTAL\n",
            "            dirs_ok = dirs_present == EXPECTED_DIR_VALUES\n",
            "            errors_ok = errors == 0\n",
            "            status_ok = rows_ok and dirs_ok and errors_ok and per_dir_ok\n",
            "            print(f\"STATUS: {'PASS' if status_ok else 'FAIL'}\")\n",
            "            print(f'expected_rows={EXPECTED_TOTAL} actual_rows={rows_total}')\n",
            "            print(f'expected_dirs={EXPECTED_DIR_VALUES} actual_dirs={dirs_present}')\n",
            "            print(f'errors={errors}')\n",
            "            print(f'symbols_unique_global={symbols_unique}')\n",
            "            for d in EXPECTED_DIR_VALUES:\n",
            "                print(f'dir={d} unique_symbols={int(by_dir.get(d, 0))}/{EXPECTED_SYMBOLS_PER_DIR}')\n",
            "print('=' * 96 + '\\n')\n",
        ],
    }

    cells = nb.get("cells", [])
    insert_at = 1 if len(cells) >= 1 else 0
    for idx, cell in enumerate(cells):
        source = "".join(cell.get("source", []))
        if "RUN_DIR =" in source:
            insert_at = idx + 1
            break
    cells.insert(insert_at, verify_cell)
    nb["cells"] = cells
    target.write_text(json.dumps(nb, ensure_ascii=True, indent=1), encoding="utf-8")
    return target


def _create_typical_strategy_charts_notebook(run_dir: Path) -> Path | None:
    template = Path("notebooks/typical_strategy_pnl_charts.ipynb")
    if not template.exists():
        return None
    target = run_dir / "typical_strategy_pnl_charts.ipynb"
    text = template.read_text(encoding="utf-8").replace("REPLACE_WITH_RUN_FOLDER_NAME", run_dir.name)
    target.write_text(text, encoding="utf-8")
    return target


def _validate_config() -> None:
    if not isinstance(BASE_PARAMS, dict):
        raise TypeError("BASE_PARAMS must be a dict.")
    if not isinstance(PARAM_SPECS, list) or not PARAM_SPECS:
        raise TypeError("PARAM_SPECS must be a non-empty list.")
    if "dir" in BASE_PARAMS:
        raise ValueError("BASE_PARAMS must not set 'dir' for dir-split run.")
    if not DIR_VALUES:
        raise ValueError("DIR_VALUES must be non-empty.")
    for d in DIR_VALUES:
        if int(d) not in (0, 1, 2):
            raise ValueError(f"DIR_VALUES can only contain 0/1/2. Got: {d}")


def _run_cmd(cmd: list[str]) -> None:
    print("Executing command:")
    print(" ".join(shlex.quote(x) for x in cmd))
    if DRY_RUN:
        return
    subprocess.run(cmd, check=True)


def _merge_subrun_artifacts(subrun_dirs: dict[int, Path], run_dir: Path) -> None:
    panel_parts: list[pd.DataFrame] = []
    progress_parts: list[pd.DataFrame] = []
    summary_parts: list[pd.DataFrame] = []

    for d, sub_dir in sorted(subrun_dirs.items()):
        panel_path = sub_dir / "all_symbols_daily_pnl.pkl"
        progress_path = sub_dir / "global_progress.pkl"
        summary_path = sub_dir / "all_symbols_run_summary.csv"

        if not panel_path.exists():
            raise FileNotFoundError(f"Missing subrun panel for dir={d}: {panel_path}")
        panel = pd.read_pickle(panel_path)
        if not isinstance(panel, pd.DataFrame):
            raise TypeError(f"Unexpected panel type for dir={d}: {type(panel)}")
        panel_parts.append(panel)

        if progress_path.exists():
            prog = pd.read_pickle(progress_path)
            if isinstance(prog, pd.DataFrame) and not prog.empty:
                p = prog.copy()
                p["dir_run"] = int(d)
                progress_parts.append(p)

        if summary_path.exists():
            s = pd.read_csv(summary_path)
            if not s.empty:
                s["dir_run"] = int(d)
                summary_parts.append(s)

    merged_panel = pd.concat(panel_parts, axis=1)
    merged_panel = merged_panel.loc[:, ~merged_panel.columns.duplicated(keep="last")]
    merged_panel = merged_panel.sort_index().fillna(0.0).astype("float32", copy=False)
    merged_panel.to_pickle(run_dir / "all_symbols_daily_pnl.pkl")

    merged_progress = pd.concat(progress_parts, ignore_index=True) if progress_parts else pd.DataFrame()
    merged_progress.to_pickle(run_dir / "global_progress.pkl")

    merged_summary = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    if not merged_summary.empty and "error" in merged_summary.columns:
        merged_summary["error"] = merged_summary["error"].fillna("").astype(str)
    merged_summary.to_csv(run_dir / "all_symbols_run_summary.csv", index=False)

    meta = pd.DataFrame(
        [{"dir_run": int(d), "subrun_dir": str(path)} for d, path in sorted(subrun_dirs.items())]
    )
    meta.to_csv(run_dir / "dir_split_subruns_latest.csv", index=False)

    print("Merged artifacts:")
    print(f"  sid_cols_total={merged_panel.shape[1]} daily_rows={merged_panel.shape[0]}")
    print(f"  merged_panel={run_dir / 'all_symbols_daily_pnl.pkl'}")
    print(f"  merged_progress={run_dir / 'global_progress.pkl'}")
    print(f"  merged_summary={run_dir / 'all_symbols_run_summary.csv'}")


def main() -> None:
    # Anchor relative data/output paths to this extracted distribution.
    import os
    os.chdir(Path(__file__).resolve().parent)
    from preflight import check_inputs
    _validate_config()
    check_inputs(sys.modules[__name__])
    out_root = Path(OUTPUT_ROOT)
    out_root.mkdir(parents=True, exist_ok=True)

    run_signature = _build_run_config_signature()
    run_dir: Path
    if RUN_NAME:
        run_dir = out_root / RUN_NAME
    elif CONTINUE_LAST and not CLEAN_OUTPUT:
        latest = _find_latest_matching_run(out_root, run_signature)
        if latest is not None:
            if _is_run_finished(latest):
                print(f"CONTINUE_LAST=True: latest matching run is already finished: {latest}")
                print("Nothing to continue.")
                return
            print(f"CONTINUE_LAST=True: continuing latest matching unfinished run: {latest}")
            run_dir = latest
        else:
            run_dir = out_root / _build_master_run_name()
    else:
        run_dir = out_root / _build_master_run_name()

    subruns_root = run_dir / "subruns"
    run_dir.mkdir(parents=True, exist_ok=True)
    subruns_root.mkdir(parents=True, exist_ok=True)
    _save_run_config_signature(run_dir, run_signature)

    split_specs = [x for x in PARAM_SPECS if str(x.get("name", "")).strip() != "dir"]
    if not split_specs:
        raise ValueError("After removing 'dir', PARAM_SPECS is empty. Add at least one non-dir parameter.")

    subrun_dirs: dict[int, Path] = {}
    for d in DIR_VALUES:
        base_params = dict(BASE_PARAMS)
        base_params["dir"] = int(d)
        subrun_name = f"dir{int(d)}"
        subrun_dir = subruns_root / subrun_name
        subrun_dirs[int(d)] = subrun_dir
        if not CLEAN_OUTPUT and _subrun_complete(subrun_dir):
            print(f"Skipping {subrun_name}: already complete.")
            _remove_subrun_notebook(subrun_dir)
            continue

        cmd = [
            sys.executable,
            "optimize_all_symbols.py",
            "--data-dir",
            DATA_DIR,
            "--pattern",
            PATTERN,
            "--strategy",
            STRATEGY,
            "--slippage-xlsx",
            SLIPPAGE_XLSX,
            "--base-params-json",
            json.dumps(base_params),
            "--param-specs-json",
            json.dumps(split_specs),
            "--population-size",
            str(POPULATION_SIZE),
            "--generations",
            str(GENERATIONS),
            "--crossover-rate",
            str(CROSSOVER_RATE),
            "--mutation-rate",
            str(MUTATION_RATE),
            "--seed",
            str(SEED),
            "--train-end",
            OUT_OF_SAMPLE_START,
            "--min-train-trades",
            str(MIN_TRAIN_TRADES),
            "--n-jobs",
            str(N_JOBS),
            "--symbol-jobs",
            str(SYMBOL_JOBS),
            "--progress-top-pct",
            str(PROGRESS_TOP_PCT),
            "--fitness-metric",
            str(FITNESS_METRIC),
            "--margin-per-contract",
            str(MARGIN_PER_CONTRACT),
            "--convert-nonusd-to-usd" if CONVERT_NONUSD_TO_USD else "--no-convert-nonusd-to-usd",
            "--output-root",
            str(subruns_root),
            "--run-name",
            subrun_name,
            "--output-pkl",
            str(subrun_dir / "all_symbols_daily_pnl.pkl"),
            "--progress-pkl",
            str(subrun_dir / "global_progress.pkl"),
            "--summary-csv",
            str(subrun_dir / "all_symbols_run_summary.csv"),
            "--resume",
        ]
        if FX_DATA_ROOT:
            cmd.extend(["--fx-data-root", FX_DATA_ROOT])
        if USE_LOOKINSIDEBAR:
            cmd.append("--use-lookinsidebar")
        if LOOKINSIDEBAR_MINUTE_DATA_DIR:
            cmd.extend(["--lookinsidebar-minute-data-dir", LOOKINSIDEBAR_MINUTE_DATA_DIR])
        if CLEAN_OUTPUT:
            cmd.append("--clean-output")
        if VALIDATE_CAUSALITY:
            cmd.append("--validate-causality")
        _run_cmd(cmd)
        if not DRY_RUN:
            _remove_subrun_notebook(subrun_dir)

    if DRY_RUN:
        return

    _merge_subrun_artifacts(subrun_dirs, run_dir)
    nb_path = _create_final_overview_notebook(
        run_dir=run_dir,
        expected_symbols_per_dir=EXPECTED_SYMBOLS_PER_DIR,
        dir_values=DIR_VALUES,
    )
    print(f"Final overview notebook: {nb_path if nb_path is not None else 'NO (template missing)'}")
    typical_nb_path = _create_typical_strategy_charts_notebook(run_dir=run_dir)
    print(f"Typical strategy PnL notebook: {typical_nb_path if typical_nb_path is not None else 'NO (template missing)'}")

    if not RUN_POST_REVIEW:
        return

    review_cmd = [
        sys.executable,
        "post_optimization_review.py",
        "--run-dir",
        str(run_dir),
        "--portfolio-sizes",
        POST_REVIEW_PORTFOLIO_SIZES,
        "--days-wf",
        str(POST_REVIEW_DAYS_WF),
        "--oos-date-start",
        OUT_OF_SAMPLE_START,
        "--train-end",
        OUT_OF_SAMPLE_START,
        "--start-date",
        POST_REVIEW_START_DATE,
        "--is-years-back",
        str(POST_REVIEW_IS_YEARS_BACK),
        "--max-workers",
        str(POST_REVIEW_MAX_WORKERS),
    ]
    out_pkl = POST_REVIEW_OUTPUT_PKL or str(run_dir / "walk_forward_portfolios.pkl")
    out_csv = POST_REVIEW_OUTPUT_CSV or str(run_dir / "walk_forward_portfolios.csv")
    out_summary = POST_REVIEW_SUMMARY_CSV or str(run_dir / "walk_forward_portfolios_summary.csv")
    review_cmd.extend(["--output-pkl", out_pkl, "--output-csv", out_csv, "--summary-csv", out_summary])
    _run_cmd(review_cmd)

    if ARCHIVE_AFTER_POST_REVIEW:
        print("Archiving large pkl artifacts...")
        for fname in ARCHIVE_PKL_FILENAMES:
            p = run_dir / fname
            ok, msg = _archive_pickle(p)
            print(f"  {fname}: {msg}{' [done]' if ok else ''}")

    if CLEAN_SUBRUN_HEAVY_ARTIFACTS_AFTER_SUCCESS:
        _cleanup_subrun_heavy_artifacts(subruns_root=subruns_root, dir_values=DIR_VALUES)


if __name__ == "__main__":
    main()
