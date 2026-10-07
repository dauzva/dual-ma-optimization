# --- IMPORTANT: set BLAS thread limits BEFORE importing numpy/pandas ---
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pickle
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from alib import aportfolio


MM_DATA_PATH: str | None = None
MM_INDEX_PATH: str | None = None
MM_COLS_PATH: str | None = None
PORTF_SIZES_G: list[int] | None = None


def _start_idx_for_years_back(all_dates: np.ndarray, oos_pos: int, years_back: int) -> int:
    """
    all_dates: full date index as datetime64[ns]
    oos_pos: position "d" used by the legacy flow
    years_back: rolling IS window length in years
    """
    oos_date = pd.Timestamp(all_dates[oos_pos - 1])
    start_date = oos_date - pd.DateOffset(years=years_back)
    return int(np.searchsorted(all_dates, np.datetime64(start_date), side="left"))


def _init_worker(mm_data_path: str, mm_index_path: str, mm_cols_path: str, portfolio_sizes: list[int]) -> None:
    global MM_DATA_PATH, MM_INDEX_PATH, MM_COLS_PATH, PORTF_SIZES_G
    MM_DATA_PATH = mm_data_path
    MM_INDEX_PATH = mm_index_path
    MM_COLS_PATH = mm_cols_path
    PORTF_SIZES_G = portfolio_sizes


def _open_df_view() -> pd.DataFrame:
    if MM_DATA_PATH is None or MM_INDEX_PATH is None or MM_COLS_PATH is None:
        raise RuntimeError("Worker memmap paths are not initialized.")
    data_mm = np.load(MM_DATA_PATH, mmap_mode="r")
    index_i8 = np.load(MM_INDEX_PATH, mmap_mode="r")
    with open(MM_COLS_PATH, "rb") as fh:
        cols = pickle.load(fh)
    idx = index_i8.view("datetime64[ns]")
    return pd.DataFrame(data_mm, index=idx, columns=cols)


def _run_wf_step(d_and_bounds: tuple[int, int, int, int]) -> tuple[int, int, np.ndarray]:
    """
    Worker-side step:
    1) rebuild read-only DataFrame view from memmap
    2) compute comsha on reduced rolling IS window
    3) return packed block of pnl slices for all requested portfolio sizes
    """
    if PORTF_SIZES_G is None:
        raise RuntimeError("Worker portfolio sizes are not initialized.")
    d, idx_from, idx_to, start_idx = d_and_bounds

    d_n_local = _open_df_view()
    d_n_reduced = d_n_local.iloc[start_idx:]

    # Map global pivot index to reduced-window coordinates.
    local_oos_pos = int(d - start_idx)
    if local_oos_pos < 0:
        local_oos_pos = 0
    if local_oos_pos >= len(d_n_reduced):
        local_oos_pos = len(d_n_reduced) - 1
    src_from = idx_from - start_idx
    src_to = idx_to - start_idx
    p_count = len(PORTF_SIZES_G)
    block = np.empty((p_count, src_to - src_from), dtype=np.float32)
    for i, p in enumerate(PORTF_SIZES_G):
        # Build each size independently so per-symbol allocation caps are enforced per target size.
        log_p = aportfolio.comsha(
            d_n_reduced,
            d_n_reduced.index[local_oos_pos],
            portfolio_size=p,
        )
        block[i, :] = np.asarray(log_p[p - 1][3][src_from:src_to], dtype=np.float32)
    return idx_from, idx_to, block


def run_walk_forward_portfolio_pnls(
    daily_pnl_panel: pd.DataFrame,
    *,
    portfolio_sizes: list[int] | tuple[int, ...] = (10, 15, 20, 30, 50, 100),
    days_wf: int = 30,
    oos_date_start: str = "2020-01-01",
    start_date: str = "2004-01-01",
    is_years_back: int = 30,
    max_workers: int = 8,
    memmap_dir: str | Path | None = None,
    cleanup_memmap: bool = True,
    verbose: bool = True,
) -> dict[int, pd.Series]:
    """
    Build walk-forward portfolio daily pnl logs for each requested portfolio size.

    Returns:
        {portfolio_size: pd.Series(daily_pnl, index=full_index)}
    """
    if daily_pnl_panel.empty:
        return {}
    if days_wf <= 0:
        raise ValueError("days_wf must be > 0.")
    if is_years_back <= 0:
        raise ValueError("is_years_back must be > 0.")

    sizes = sorted({int(x) for x in portfolio_sizes if int(x) > 0})
    if not sizes:
        raise ValueError("portfolio_sizes must contain at least one positive integer.")

    d_n = daily_pnl_panel.copy()
    d_n.index = pd.to_datetime(d_n.index)
    d_n = d_n.sort_index()
    d_n = d_n.loc[d_n.index >= pd.Timestamp(start_date)]
    if d_n.empty:
        raise ValueError("No rows remain after start_date filter.")

    all_date_n = np.array(d_n.index).astype("datetime64[ns]")
    oos_start = np.datetime64(oos_date_start)
    first_oos_idx = int(np.searchsorted(all_date_n, oos_start, side="left"))
    if first_oos_idx <= 0:
        raise ValueError("oos_date_start is at/before first data point.")

    out = {p: np.zeros(len(all_date_n), dtype=np.float32) for p in sizes}

    if memmap_dir is None:
        mm_root = Path(tempfile.mkdtemp(prefix="wf_memmap_"))
        remove_mm_root = cleanup_memmap
    else:
        mm_root = Path(memmap_dir)
        mm_root.mkdir(parents=True, exist_ok=True)
        remove_mm_root = False

    mm_data_path = str(mm_root / "d_n_data.npy")
    mm_index_path = str(mm_root / "d_n_index.npy")
    mm_cols_path = str(mm_root / "d_n_cols.pickle")

    np.save(mm_data_path, d_n.values)
    np.save(mm_index_path, all_date_n.view("int64"))
    with open(mm_cols_path, "wb") as fh:
        pickle.dump(list(d_n.columns), fh)

    try:
        initial_d = first_oos_idx
        initial_start_idx = _start_idx_for_years_back(all_date_n, initial_d, is_years_back)
        d_n_reduced0 = d_n.iloc[initial_start_idx:]
        local_oos_pos0 = initial_d - 1 - initial_start_idx
        fill_to = min(len(all_date_n), first_oos_idx + days_wf)
        src_to = fill_to - initial_start_idx
        for p in sizes:
            # Build each size independently so per-symbol allocation caps are enforced per target size.
            log0_p = aportfolio.comsha(
                d_n_reduced0,
                d_n_reduced0.index[local_oos_pos0],
                portfolio_size=p,
            )
            # Preserve the initial portfolio's fitted IS history for review charts.
            # Subsequent walk-forward blocks still write only their OOS slices.
            out[p][initial_start_idx:fill_to] = np.asarray(
                log0_p[p - 1][3][:src_to],
                dtype=np.float32,
            )

        if verbose:
            print(
                "Initial block:",
                "oos at",
                d_n_reduced0.index[local_oos_pos0],
                "up to(including)",
                all_date_n[fill_to - 1],
            )

        tasks: list[tuple[int, int, int, int]] = []
        d = first_oos_idx + days_wf - 1
        while d < len(all_date_n):
            idx_from = d + 1
            idx_to = min(len(all_date_n), d + days_wf + 1)
            start_idx = _start_idx_for_years_back(all_date_n, d, is_years_back)
            tasks.append((d, idx_from, idx_to, start_idx))
            d += days_wf

        if tasks:
            total_tasks = len(tasks)
            done = 0
            with ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_init_worker,
                initargs=(mm_data_path, mm_index_path, mm_cols_path, sizes),
            ) as executor:
                futures = [executor.submit(_run_wf_step, t) for t in tasks]
                for future in as_completed(futures):
                    idx_from, idx_to, block = future.result()
                    done += 1
                    if verbose:
                        start_dt = all_date_n[idx_from:idx_to][0]
                        end_dt = all_date_n[idx_from:idx_to][-1]
                        print(
                            f"\rWF progress {done}/{total_tasks} "
                            f"[{str(start_dt)[:10]} -> {str(end_dt)[:10]}]",
                            end="",
                            flush=True,
                        )
                    for r, p in enumerate(sizes):
                        out[p][idx_from:idx_to] = block[r, :]
            if verbose:
                print()
    finally:
        if remove_mm_root:
            try:
                for p in [mm_data_path, mm_index_path, mm_cols_path]:
                    if os.path.exists(p):
                        os.remove(p)
                os.rmdir(mm_root)
            except OSError:
                pass

    return {
        p: pd.Series(out[p], index=pd.to_datetime(all_date_n), name=f"wf_portfolio_{p}")
        for p in sizes
    }


def load_panel_from_pickle(path: str | Path) -> pd.DataFrame:
    panel = pd.read_pickle(path)
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("Loaded object is not a pandas DataFrame.")
    return panel


if __name__ == "__main__":
    # Minimal example:
    # 1) load a saved SID daily pnl panel
    # 2) run walk-forward portfolio construction
    # 3) save result dict
    sample_input = Path("C:/tmp/example/loaded_data_panel.pkl")
    if sample_input.exists():
        panel = load_panel_from_pickle(sample_input)
        wf = run_walk_forward_portfolio_pnls(panel)
        out_path = sample_input.with_name("walk_forward_pnl_log.pickle")
        with open(out_path, "wb") as fh:
            pickle.dump(wf, fh)
        print(f"Saved: {out_path}")
    else:
        print(f"Input not found: {sample_input}")
