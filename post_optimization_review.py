from __future__ import annotations

import argparse
import ctypes
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from alib.walk_forward_fast_parallel_partial_in_sample_potf_sizes_loop import run_walk_forward_portfolio_pnls

DEFAULT_RUN_DIR = "outputs/optimization_runs/REPLACE_WITH_RUN_FOLDER_NAME"


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except OSError:
        try:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except OSError:
            pass


def _annualized_sharpe(daily_pnl: pd.Series) -> float:
    x = pd.to_numeric(daily_pnl, errors="coerce").fillna(0.0)
    if x.empty:
        return 0.0
    std = float(x.std(ddof=0))
    if std == 0.0:
        return 0.0
    return float((x.mean() / std) * (252.0 ** 0.5))


def _parse_sizes(text: str) -> list[int]:
    vals = [int(x.strip()) for x in text.split(",") if x.strip()]
    vals = sorted({v for v in vals if v > 0})
    if not vals:
        raise ValueError("portfolio-sizes must contain at least one positive integer.")
    return vals


def _available_memory_bytes() -> int | None:
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    # Windows fallback without external dependency.
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        if ok:
            return int(stat.ullAvailPhys)
    except Exception:
        pass
    return None


def _estimate_safe_workers(
    *,
    panel_rows: int,
    panel_cols: int,
    train_end: pd.Timestamp,
    index: pd.DatetimeIndex,
    requested_workers: int,
) -> int:
    # Estimate worker memory from dominant allocation in comsha:
    # temporary arrays around IS window size x sid_count in float32.
    # Use a conservative multiplier because numpy often needs extra temporaries.
    if requested_workers <= 1 or panel_rows <= 0 or panel_cols <= 0:
        return max(1, int(requested_workers))
    avail = _available_memory_bytes()
    if avail is None or avail <= 0:
        return max(1, int(requested_workers))

    idx = pd.to_datetime(index)
    is_rows = int((idx < train_end).sum())
    if is_rows <= 0:
        is_rows = max(1, int(panel_rows * 0.7))

    # float32 matrix bytes
    matrix_bytes = float(is_rows) * float(panel_cols) * 4.0
    # Conservative per-worker estimate: matrix + std/mean buffers + overhead
    per_worker = int(matrix_bytes * 2.6 + 256 * 1024 * 1024)
    if per_worker <= 0:
        return max(1, int(requested_workers))

    reserve = int(max(1.5 * 1024**3, avail * 0.25))
    budget = max(0, int(avail - reserve))
    safe = max(1, int(budget // per_worker))
    return max(1, min(int(requested_workers), safe))


def _resolve_panel_path(run_dir: Path) -> Path:
    candidates = [
        run_dir / "all_symbols_daily_pnl.pkl",
        run_dir / "all_symbols_daily_pnl.pkl.zip",
        run_dir / "daily_pnl_panel.pkl",
        run_dir / "daily_pnl_panel.pkl.zip",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No SID panel pickle found in {run_dir}. Expected one of: {candidates}")


def _read_panel(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".pkl")]
            if not names:
                raise FileNotFoundError(f"No .pkl member found in archive: {path}")
            with zf.open(names[0], "r") as fh:
                panel = pd.read_pickle(fh)
    else:
        panel = pd.read_pickle(path)
    if not isinstance(panel, pd.DataFrame):
        raise TypeError(f"Panel is not a DataFrame: {path}")
    return panel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Post-optimization review: build walk-forward portfolios from SID panel.")
    p.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help="Optimization run directory under outputs/optimization_runs/...")
    p.add_argument("--portfolio-sizes", default="10,15,20,30,50,100")
    p.add_argument("--days-wf", type=int, default=30)
    p.add_argument("--oos-date-start", default="2020-01-01")
    p.add_argument("--train-end", default="2020-01-01")
    p.add_argument("--start-date", default="2004-01-01")
    p.add_argument("--is-years-back", type=int, default=30)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--memmap-dir", default="")
    p.add_argument("--keep-memmap", action="store_true")
    p.add_argument("--output-pkl", default="")
    p.add_argument("--output-csv", default="")
    p.add_argument("--summary-csv", default="")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    _safe_print(f"[1/5] Resolving input panel in {run_dir}")
    panel_path = _resolve_panel_path(run_dir)
    panel = _read_panel(panel_path)
    _safe_print(f"Loaded panel: rows={panel.shape[0]} cols={panel.shape[1]} path={panel_path}")

    sizes = _parse_sizes(args.portfolio_sizes)
    _safe_print(
        f"[2/5] Running walk-forward portfolio build: sizes={sizes} days_wf={args.days_wf} "
        f"oos_start={args.oos_date_start} is_years_back={args.is_years_back} workers={args.max_workers}"
    )
    max_workers_requested = max(1, int(args.max_workers))
    safe_workers = _estimate_safe_workers(
        panel_rows=int(panel.shape[0]),
        panel_cols=int(panel.shape[1]),
        train_end=pd.Timestamp(args.train_end),
        index=pd.to_datetime(panel.index),
        requested_workers=max_workers_requested,
    )
    if safe_workers < max_workers_requested:
        _safe_print(
            f"Pre-capping workers based on memory estimate: requested={max_workers_requested} "
            f"safe={safe_workers}"
        )
    max_workers_requested = safe_workers
    workers_try = max_workers_requested
    wf: dict[int, pd.Series] | None = None
    while workers_try >= 1:
        try:
            _safe_print(f"Attempting walk-forward build with max_workers={workers_try}")
            wf = run_walk_forward_portfolio_pnls(
                panel,
                portfolio_sizes=sizes,
                days_wf=int(args.days_wf),
                oos_date_start=args.oos_date_start,
                start_date=args.start_date,
                is_years_back=int(args.is_years_back),
                max_workers=workers_try,
                memmap_dir=(Path(args.memmap_dir) if args.memmap_dir else None),
                cleanup_memmap=not bool(args.keep_memmap),
                verbose=not bool(args.quiet),
            )
            break
        except Exception as exc:
            txt = str(exc)
            is_mem = isinstance(exc, MemoryError) or isinstance(exc, np.core._exceptions._ArrayMemoryError) or ("ArrayMemoryError" in txt)
            if not is_mem or workers_try == 1:
                raise
            next_workers = max(1, workers_try // 2)
            _safe_print(
                f"Memory pressure detected at max_workers={workers_try}. "
                f"Retrying with max_workers={next_workers}."
            )
            workers_try = next_workers
    if wf is None:
        raise RuntimeError("Walk-forward build failed before producing output.")
    if not wf:
        raise ValueError("Walk-forward output is empty.")
    built_sizes = sorted(int(k) for k in wf.keys())
    _safe_print(f"Built portfolio sizes: {built_sizes}")

    _safe_print("[3/5] Building output tables")
    wf_df = pd.concat(wf.values(), axis=1).sort_index()
    summary_rows: list[dict[str, object]] = []
    train_end = pd.Timestamp(args.train_end)
    for p in sizes:
        s = wf[p]
        ins = s[s.index < train_end]
        oos = s[s.index >= train_end]
        summary_rows.append(
            {
                "portfolio_size": p,
                "rows": int(len(s)),
                "total_pnl": float(s.sum()),
                "is_pnl": float(ins.sum()) if not ins.empty else 0.0,
                "oos_pnl": float(oos.sum()) if not oos.empty else 0.0,
                "is_sharpe": _annualized_sharpe(ins),
                "oos_sharpe": _annualized_sharpe(oos),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("portfolio_size").reset_index(drop=True)
    _safe_print("Per-size rows: " + ", ".join(f"{int(r['portfolio_size'])}:{int(r['rows'])}" for _, r in summary.iterrows()))

    out_pkl = Path(args.output_pkl) if args.output_pkl else run_dir / "walk_forward_portfolios.pkl"
    out_csv = Path(args.output_csv) if args.output_csv else None
    out_summary = Path(args.summary_csv) if args.summary_csv else None

    _safe_print("[4/5] Saving artifacts")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    wf_df.to_pickle(out_pkl)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        wf_df.to_csv(out_csv)
    if out_summary is not None:
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_summary, index=False)

    _safe_print("[5/5] Completed")
    _safe_print(f"saved_wf_pkl: {out_pkl}")
    _safe_print(f"saved_wf_csv: {out_csv if out_csv is not None else 'NO'}")
    _safe_print(f"saved_summary_csv: {out_summary if out_summary is not None else 'NO'}")
    _safe_print(f"elapsed_sec: {time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
