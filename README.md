# Dual-MA optimization bundle

Standalone source distribution for `run_all_symbols_optimization_dir_split.py`.
The only strategy included or selectable is `dual_ma_cross`. It includes the
execution engines, binary `.dat` reader, genetic optimizer, FX conversion,
walk-forward portfolio selection, reporting templates, and behavioral tests.
No original market data, slippage workbook, saved results, repository history,
IDE configuration, virtual environment, or other strategy source is included.

## Setup and run (Windows)

1. Install Python 3.12 (64-bit), including the Windows Python launcher.
2. Extract the ZIP completely to a writable folder.
3. Double-click `setup.bat`. Internet access is required to install packages.
   Setup creates a local `.venv` and runs the included tests.
4. For a data-free demonstration, open a terminal in the extracted folder and run:

   ```powershell
   .\.venv\Scripts\python.exe -B demo.py
   ```

5. Supply the real-data files described below, review the runner's USER CONFIG,
   then double-click `run.bat`, or run:

   ```powershell
   .\.venv\Scripts\python.exe -B run_all_symbols_optimization_dir_split.py
   ```

The demo generates synthetic daily bars and minute bars in a new temporary
directory, performs all three direction optimizations, merges results, runs
portfolio post-review, creates notebooks, and verifies the ZIP artifacts. It
prints the output location and preserves it. Demo overrides (small population,
three minimum entries, no transaction costs) apply only to that demo process;
they do not change the main runner's settings. Synthetic results are not
performance estimates for real markets.

For macOS/Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip
install -r requirements.txt` and the equivalent `.venv/bin/python` commands.
The bundled versions were tested on Windows with Python 3.12.2.

## Real-data layout

```text
data/
  1440min/A_OHLCV_<SYMBOL>_minutes_1440_<SESSION>.dat
  1min/A_OHLCV_<SYMBOL>_minutes_1_<SESSION>.dat
  1min/A_OHLCV_EURUSD_minutes_1.dat  # required for EUR contracts
  1min/A_OHLCV_GBPUSD_minutes_1.dat  # required for GBP contracts
  slippage.xlsx
```

Example pair: `A_OHLCV_@ES_minutes_1440_1703-1557.dat` and
`A_OHLCV_@ES_minutes_1_1703-1557.dat`. These are the project's binary OHLCV
format-3 files, with tick size, big-point value, symbol, timezone, session,
and bar records. Renaming a CSV to `.dat` will not work. Obtain matching daily
and minute histories in that format; confirm minute coverage over the daily
history. The preflight checks matching filenames, not complete minute coverage.

Supply the original-format `slippage.xlsx`: first worksheet, column A contains
symbols, column B contains combined slippage/commission per contract per fill.
The reader expects symbol cells stored as shared strings. Reuse the compatible
workbook from the source project. Setting `SLIPPAGE_XLSX = ""` explicitly opts
into zero-cost execution; it is used only for the synthetic demo by default.

`DATA_DIR`, `LOOKINSIDEBAR_MINUTE_DATA_DIR`, `SLIPPAGE_XLSX`, `FX_DATA_ROOT`, and
`OUTPUT_ROOT` can be changed to absolute paths. Relative paths resolve from the
extracted package root. With USD conversion enabled, EUR/GBP contracts require
their corresponding FX files. Missing required files fail before optimization.

## Current main-run settings

- Daily SMA signals; orders execute at the next bar's open.
- An opposite cross exits a one-sided position or reverses in both-direction mode.
- `s` is the stop ATR multiple; `x` is the target ATR multiple. ATR is frozen at
  the signal close; raw bracket levels are anchored to the next open and persist.
- After a stop/target exit, another cross is required for re-entry.
- One-minute look-inside-bar resolves ambiguous stop/target hit order. When a
  minute window is unavailable, the shared engine can fall back to its bar-path
  assumption. Within a single minute, that same path assumption still applies.
- All executed prices use global floor-to-tick rounding.
- Fast SMA 5–50, slow SMA 51–250, ATR 5–50, stop 0.5–5 ATR, target 0.5–10 ATR.
- Direction runs: short-only, long-only, both; population 500, generations 6.
- Training ends before 2020-01-01; minimum in-sample entries: 20.
- A SID is kept only when in-sample PnL is positive and the number of ENTRY or
  ENTRY_REV fills strictly before the training cutoff meets that minimum.
- Expected symbols per direction: 55 (the 55 bundled symbols). Change `EXPECTED_SYMBOLS_PER_DIR` when
  sharing a smaller universe. Preflight reports the actual count if it differs.
- Symbol workers: 13; post-review workers: 15. Reduce these for smaller machines;
  each symbol worker may load a large minute history.

The full run may be expensive. Review population/generations, worker counts,
and data coverage before launching it. `CONTINUE_LAST=True` resumes a matching
unfinished run or exits if that matching run has already finished.

## Outputs and notebooks

Outputs are under `outputs/optimization_runs/<run-name>/`: daily SID PnL,
generation progress, run summary, walk-forward portfolios, and two notebooks.
Large PnL pickles are ZIP-archived after post-review. Heavy intermediate subrun
pickles are cleaned after a successful merge/post-review, as in the source runner.

To use the included clean PnL notebooks:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open a notebook inside the completed run folder. The overview displays run
coverage and portfolio curves; the individual-SID notebook ranks by in-sample
Sharpe and plots selected dual-MA curves. These compact templates do not include
the source project's separate trade-by-trade chart gallery.

`PACKAGE_MANIFEST.json` records the shipped filenames and SHA-256 hashes.
`verify_installation.py` checks the bundled strategy and engine behavior without
real data. `demo.py` checks the complete script workflow including child processes.
