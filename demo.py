"""Exercise the complete runner using generated, non-market data."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def write_dat(path: Path, frame: pd.DataFrame, minutes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<ii", 1111111111, 3))
        fh.write(struct.pack("<dd", 0.01, 1.0))
        for value in ("US", "DEMO", "@DEMO", "Synthetic data - not market observations", "minutes"):
            encoded = value.encode("ascii")
            fh.write(struct.pack("<i", len(encoded)))
            fh.write(encoded)
        fh.write(struct.pack("<i", minutes))
        for value in ("America/New_York", "0000-1600"):
            encoded = value.encode("ascii")
            fh.write(struct.pack("<i", len(encoded)))
            fh.write(encoded)
        records = np.empty((len(frame), 6), dtype="<f8")
        records[:, 0] = (frame.index - pd.Timestamp("1899-12-30")) / pd.Timedelta(days=1)
        records[:, 1:5] = frame[["open", "high", "low", "close"]].to_numpy()
        records[:, 5] = 1.0
        fh.write(records.tobytes())


def make_demo_data(root: Path) -> None:
    index = pd.bdate_range("2017-01-02", periods=1100) + pd.Timedelta(hours=16)
    t = np.arange(len(index), dtype=float)
    close = 100 + 20 * np.sin(2 * np.pi * t / 80) + 0.005 * t
    open_ = np.r_[close[0], close[:-1]]
    daily = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.15,
                          "low": np.minimum(open_, close) - 0.15, "close": close}, index=index)
    write_dat(root / "1440min/A_OHLCV_@DEMO_minutes_1440_0000-1600.dat", daily, 1440)
    rows, times = [], []
    for ts, row in daily.iterrows():
        points = [row.open, row.low, row.high, row.close, row.close]
        for j in range(4):
            a, b = points[j:j + 2]
            rows.append((a, max(a, b), min(a, b), b))
            times.append(ts - pd.Timedelta(minutes=3 - j))
    minute = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(times))
    write_dat(root / "1min/A_OHLCV_@DEMO_minutes_1_0000-1600.dat", minute, 1)


def main() -> None:
    import run_all_symbols_optimization_dir_split as runner
    demo_root = Path(tempfile.mkdtemp(prefix="dual_ma_demo_"))
    data_root = demo_root / "data"
    make_demo_data(data_root)
    runner.DATA_DIR = str(data_root / "1440min")
    runner.LOOKINSIDEBAR_MINUTE_DATA_DIR = str(data_root / "1min")
    runner.EXPECTED_SYMBOLS_PER_DIR = 1
    runner.POPULATION_SIZE = 8
    runner.GENERATIONS = 1
    runner.SYMBOL_JOBS = 2
    runner.N_JOBS = 1
    runner.MIN_TRAIN_TRADES = 3
    runner.BASE_PARAMS = {"poz": 1, "qty_atr_period": 50, "risk_dollars": 10000.0}
    runner.PARAM_SPECS = [
        {"name": "dir", "lower": 0, "upper": 2, "kind": "int"},
        {"name": "fast_period", "lower": 3, "upper": 5, "kind": "int"},
        {"name": "slow_period", "lower": 10, "upper": 14, "kind": "int"},
        {"name": "atr_period", "lower": 10, "upper": 20, "kind": "int"},
        {"name": "s", "lower": 2.0, "upper": 3.0, "kind": "float", "decimals": 2},
        {"name": "x", "lower": 3.0, "upper": 4.0, "kind": "float", "decimals": 2},
    ]
    runner.SLIPPAGE_XLSX = ""
    runner.CONVERT_NONUSD_TO_USD = False
    runner.OUTPUT_ROOT = str(demo_root / "outputs")
    runner.RUN_NAME = "synthetic_demo"
    runner.CONTINUE_LAST = False
    runner.POST_REVIEW_PORTFOLIO_SIZES = "1,2"
    runner.POST_REVIEW_MAX_WORKERS = 2
    runner.POST_REVIEW_DAYS_WF = 60
    runner.POST_REVIEW_START_DATE = "2017-01-01"
    runner.ARCHIVE_MIN_SIZE_MB = 0
    runner.main()
    run_dir = demo_root / "outputs/synthetic_demo"
    summary = pd.read_csv(run_dir / "all_symbols_run_summary.csv")
    assert len(summary) == 3
    assert summary["error"].fillna("").eq("").all()
    with zipfile.ZipFile(run_dir / "all_symbols_daily_pnl.pkl.zip") as zf:
        with zf.open("all_symbols_daily_pnl.pkl") as fh:
            panel = pd.read_pickle(fh)
    assert panel.shape[1] > 0 and panel.ne(0).any().any()
    wf_summary = pd.read_csv(run_dir / "walk_forward_portfolios_summary.csv")
    assert set(wf_summary.portfolio_size) == {1, 2}
    for name in ("post_optimization_overview.ipynb", "typical_strategy_pnl_charts.ipynb"):
        assert (run_dir / name).is_file()
    print(json.dumps({"demo": "PASS", "run_dir": str(run_dir), "direction_runs": len(summary),
                      "saved_sid_columns": panel.shape[1], "walk_forward_sizes": [1, 2]}))


if __name__ == "__main__":
    main()
