"""fastbt must reproduce the original DataFrame implementation exactly.

Every test runs the original pandas path (``strategies.DualMACross`` + ``alib`` engines) and fastbt on the same input and
compares trades / bars / daily PnL / signals with ``check_exact=True``.  Tests on the real @ES/@CL files are skipped when the
data folder is absent; the synthetic-data tests need nothing.
"""
from __future__ import annotations

import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fastbt as fb  # noqa: E402
from alib.deap_optimizer import annualized_sharpe_from_daily_pnl  # noqa: E402
from alib.execution_engine import EngineConfig, run_signal_engine  # noqa: E402
from alib.execution_engine_lookinsidebar import LookInsideBarConfig, run_signal_engine_lookinsidebar  # noqa: E402
from alib.strategy_runner import RunConfig, run_strategy as original_run_strategy  # noqa: E402
from strategies.DualMACross import generateDualMACrossSignals  # noqa: E402

DATA = ROOT / "data"


# ------------------------------------------------------------------------------------------------ helpers
def assert_same(orig_bars, orig_trades, orig_daily, orig_signals, res: fb.BacktestResult):
    cols = ["open", "high", "low", "close", "position", "cash", "equity", "bar_pnl"]
    pd.testing.assert_frame_equal(orig_bars[cols], res.bars[cols], check_exact=True)
    if len(orig_trades):
        pd.testing.assert_frame_equal(orig_trades, res.trades, check_exact=True)
    else:
        assert len(res.trades) == 0
    pd.testing.assert_series_equal(orig_daily, res.daily_pnl, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(orig_signals, res.signals, check_exact=True)


SUMMARY_KEYS = ("bars", "fills", "final_position", "net_pnl", "total_commission", "ending_equity", "cost_per_contract",
                "lookinsidebar_ambiguous_bars", "lookinsidebar_resolved_with_minute")


def compare_summary(orig: dict, new: dict):
    for k in SUMMARY_KEYS:
        if k in orig:                       # the engine without look-inside does not report the look-inside counters
            assert orig[k] == new[k], k
        elif k.startswith("lookinsidebar"):
            assert new[k] == 0.0, k


def drawdown(bars: pd.DataFrame, start: float) -> float:
    eq = bars["equity"].to_numpy()
    peak = np.maximum.accumulate(np.r_[start, eq])[1:]
    return float((peak - eq).max())


def synthetic(n=900, seed=1, minutes_per_day=30):
    """A noisy trending random walk with 1-minute bars inside every daily bar (so look-inside bars do occur)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n) + pd.Timedelta(hours=16)
    minute_frames, o, h, l, c = [], [], [], [], []
    px = 100.0
    for d in days:
        steps = np.cumsum(rng.normal(0.0, 0.25, minutes_per_day)) + px
        steps = np.round(steps / 0.25) * 0.25
        mo = np.r_[px, steps[:-1]]
        mh = np.maximum(mo, steps) + np.round(rng.uniform(0, 0.4, minutes_per_day) / 0.25) * 0.25
        ml = np.minimum(mo, steps) - np.round(rng.uniform(0, 0.4, minutes_per_day) / 0.25) * 0.25
        idx = d - pd.Timedelta(minutes=1) * np.arange(minutes_per_day)[::-1]
        minute_frames.append(pd.DataFrame({"open": mo, "high": mh, "low": ml, "close": steps}, index=idx))
        o.append(mo[0]); h.append(mh.max()); l.append(ml.min()); c.append(steps[-1])
        px = steps[-1] + rng.normal(0, 0.3) * 0.25
    daily = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=pd.DatetimeIndex(days, name="datetime"))
    minute = pd.concat(minute_frames)
    minute.index.name = "datetime"
    return daily, minute


def original_on_frames(daily, minute, params, *, lookinsidebar, cost=0.0, ign=30, start=0.0):
    sig = generateDualMACrossSignals(daily, big_point_value=50.0, **params)
    cfg = EngineConfig(symbol="@SYN", big_point_value=50.0, tick_size=0.25, bar_path="ADAPTIVE_OPEN_DISTANCE",
                       cost_per_contract=cost, starting_cash=start, ignore_first_bars=ign)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if lookinsidebar:
            r = run_signal_engine_lookinsidebar(ohlc=daily, signals=sig, config=cfg,
                                                lookinsidebar=LookInsideBarConfig(enabled=True, minute_ohlc=minute))
        else:
            r = run_signal_engine(ohlc=daily, signals=sig, config=cfg)
    return r, sig


# ------------------------------------------------------------------------------------------------ synthetic data
SYN_CASES = [
    dict(fast_period=3, slow_period=9, atr_period=5, s=0.5, x=0.5, dir=2),
    dict(fast_period=5, slow_period=20, atr_period=10, s=0.3, x=0.4, dir=1),
    dict(fast_period=4, slow_period=15, atr_period=7, s=0.4, x=0.3, dir=0),
    dict(fast_period=3, slow_period=12, atr_period=5, s=1.5, x=0.0, dir=2),       # stop only
    dict(fast_period=3, slow_period=12, atr_period=5, s=0.0, x=1.5, dir=2),       # target only
    dict(fast_period=3, slow_period=12, atr_period=5, s=0.0, x=0.0, dir=2),       # no brackets: signal exits / reversals only
    dict(fast_period=2, slow_period=6, atr_period=3, s=0.2, x=0.2, dir=2, poz=3),  # fixed 3 contracts
    dict(fast_period=6, slow_period=24, atr_period=8, s=2.0, x=3.0, dir=2, risk_dollars=2500.0, qty_atr_period=10),
]


@pytest.fixture(scope="module")
def syn():
    daily, minute = synthetic()
    md = fb.MarketData.from_dataframe(daily, minute=minute, tick_size=0.25, big_point_value=50.0, symbol="@SYN")
    return daily, minute, md


@pytest.mark.parametrize("params", SYN_CASES)
@pytest.mark.parametrize("lookinsidebar", [True, False])
@pytest.mark.parametrize("cost", [0.0, 2.5])
def test_synthetic_single_run(syn, params, lookinsidebar, cost):
    daily, minute, md = syn
    r, sig = original_on_frames(daily, minute, params, lookinsidebar=lookinsidebar, cost=cost)
    res = fb.backtest(md, fb.DualMACross(**params), ignore_first_bars=30, cost_per_contract=cost, lookinsidebar=lookinsidebar)
    assert_same(r.bars, r.trades, r.daily_pnl, sig, res)
    compare_summary(r.summary, res.summary)
    assert res.max_drawdown == drawdown(r.bars, 0.0)
    assert res.sharpe == pytest.approx(annualized_sharpe_from_daily_pnl(r.daily_pnl), rel=1e-9, abs=1e-12)


def test_synthetic_exercises_lookinside(syn):
    _, _, md = syn
    res = fb.backtest(md, fb.DualMACross(**SYN_CASES[0]), ignore_first_bars=30)
    assert res.summary["lookinsidebar_ambiguous_bars"] > 5, "test data must contain look-inside bars"
    assert res.summary["fills"] > 20


def test_starting_cash(syn):
    daily, minute, md = syn
    params = SYN_CASES[0]
    r, sig = original_on_frames(daily, minute, params, lookinsidebar=True, start=12345.0)
    res = fb.backtest(md, fb.DualMACross(**params), ignore_first_bars=30, starting_cash=12345.0)
    assert_same(r.bars, r.trades, r.daily_pnl, sig, res)
    assert res.summary["net_pnl"] == r.summary["net_pnl"]
    assert res.max_drawdown == drawdown(r.bars, 12345.0)


def test_sweep_matches_single_runs(syn):
    _, _, md = syn
    grid = fb.param_grid(fast_period=[2, 3, 5, 8], slow_period=[10, 20, 40], atr_period=[5, 14], s=[0.0, 0.3, 1.0],
                         x=[0.0, 0.3, 1.0], dir=[0, 1, 2])
    tbl = fb.sweep(md, grid, ignore_first_bars=30)
    assert len(tbl) == len(grid) > 300
    rng = random.Random(3)
    for k in rng.sample(range(len(grid)), 60):
        row = grid.iloc[k]
        res = fb.backtest(md, fb.DualMACross(**{c: (int(row[c]) if c not in ("s", "x", "risk_dollars") else float(row[c]))
                                                for c in grid.columns}), ignore_first_bars=30)
        t = tbl.iloc[k]
        assert t.fills == res.summary["fills"]
        assert t.ending_equity == res.summary["ending_equity"]
        assert t.ambiguous == res.summary["lookinsidebar_ambiguous_bars"]
        assert t.max_drawdown == res.max_drawdown
        assert t.sharpe == pytest.approx(res.sharpe, rel=1e-12, abs=1e-12)


def test_sweep_matches_original_engine(syn):
    daily, minute, md = syn
    grid = fb.param_grid(fast_period=[3, 6], slow_period=[12, 30], atr_period=[7], s=[0.0, 0.4], x=[0.4], dir=[0, 1, 2])
    tbl = fb.sweep(md, grid, ignore_first_bars=30)
    for k in range(len(grid)):
        p = {c: (int(grid.iloc[k][c]) if c not in ("s", "x", "risk_dollars") else float(grid.iloc[k][c])) for c in grid.columns}
        r, _ = original_on_frames(daily, minute, p, lookinsidebar=True)
        t = tbl.iloc[k]
        assert t.fills == r.summary["fills"]
        assert t.ending_equity == r.summary["ending_equity"]
        assert t.net_pnl == r.summary["net_pnl"]
        assert t.max_drawdown == drawdown(r.bars, 0.0)
        assert t.sharpe == pytest.approx(annualized_sharpe_from_daily_pnl(r.daily_pnl), rel=1e-9, abs=1e-12)


def test_slice_is_a_causal_prefix(syn):
    """Backtesting a slice must give the same fills as the full run up to the cut (and exact tr / minute windows)."""
    daily, minute, md = syn
    cut = daily.index[600]
    head = md.slice(end=cut)
    assert head.n == 600 and np.array_equal(head.tr, md.tr[:600])
    assert np.array_equal(head.mts, md.mts[: md.win_end[599]])
    mid = md.slice(start=daily.index[200], end=cut)
    assert mid.n == 400 and np.array_equal(mid.mlow[mid.win_start[0]: mid.win_end[0]], md.mlow[md.win_start[200]: md.win_end[200]])
    for params in SYN_CASES[:4]:
        full = fb.backtest(md, fb.DualMACross(**params), ignore_first_bars=30)
        part = fb.backtest(head, fb.DualMACross(**params), ignore_first_bars=30)
        ft = full.trades[full.trades.index < cut]
        pt = part.trades
        pd.testing.assert_frame_equal(ft.drop(columns="position_after"), pt.drop(columns="position_after"), check_exact=True)
        pd.testing.assert_series_equal(full.bars["bar_pnl"].iloc[:599], part.bars["bar_pnl"].iloc[:599], check_exact=True)
    with pytest.raises(ValueError):
        md.slice(start=daily.index[-1])


def test_no_trades_edge_case(syn):
    daily, minute, md = syn
    res = fb.backtest(md, fb.DualMACross(fast_period=3, slow_period=9), ignore_first_bars=len(daily))
    assert res.summary["fills"] == 0 and res.trades.empty
    assert (res.bars["equity"] == 0.0).all() and res.sharpe == 0.0 and res.max_drawdown == 0.0


def test_parameter_validation():
    with pytest.raises(ValueError, match="fast_period must be smaller"):
        fb.DualMACross(fast_period=60, slow_period=60)
    with pytest.raises(ValueError, match="dir must be"):
        fb.DualMACross(dir=3)
    with pytest.raises(ValueError, match="positive integer"):
        fb.DualMACross(atr_period=0)
    with pytest.raises(ValueError, match="row 1"):
        fb.sweep(fb.MarketData.from_dataframe(*[synthetic(100)[0]], tick_size=0.25, big_point_value=50.0),
                 pd.DataFrame({"fast_period": [5, 50], "slow_period": [20, 20]}))


# ------------------------------------------------------------------------------------------------ real data
def _have(symbol):
    try:
        fb.find_dat_files(symbol, DATA)
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have("@ES"), reason="data/ folder not present")
@pytest.mark.parametrize("symbol", [s for s in ("@ES", "@CL") if _have(s)])
@pytest.mark.parametrize("params", [
    dict(fast_period=20, slow_period=60, atr_period=20, s=2.0, x=3.0, dir=2),
    dict(fast_period=5, slow_period=30, atr_period=10, s=0.3, x=0.35, dir=2),       # tight brackets: many look-inside bars
    dict(fast_period=8, slow_period=40, atr_period=14, s=0.5, x=0.0, dir=1),
    dict(fast_period=12, slow_period=90, atr_period=10, s=0.0, x=1.0, dir=0),
])
def test_real_data_run_strategy_dropin(symbol, params):
    daily, minute = fb.find_dat_files(symbol, DATA)
    for lib in (True, False):
        cfg = RunConfig(dat_path=daily, strategy_params=dict(params), slippage_xlsx=None, use_lookinsidebar=lib,
                        lookinsidebar_minute_data_dir=minute.parent, output_mode="daily_pnl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o = original_run_strategy(cfg)
        n = fb.run_strategy(cfg)
        cols = ["open", "high", "low", "close", "position", "cash", "equity", "bar_pnl"]
        pd.testing.assert_frame_equal(o["bars"][cols], n["bars"][cols], check_exact=True)
        pd.testing.assert_frame_equal(o["trades"], n["trades"], check_exact=True)
        pd.testing.assert_series_equal(o["daily_pnl"], n["daily_pnl"], check_exact=True)
        pd.testing.assert_frame_equal(o["signals"], n["signals"], check_exact=True)
        compare_summary(o["summary"], n["summary"])
        assert o["summary"]["use_lookinsidebar"] == n["summary"]["use_lookinsidebar"]


@pytest.mark.skipif(not _have("@ES"), reason="data/ folder not present")
@pytest.mark.parametrize("override", [dict(history_start="2005-06-01"), dict(big_point_value=25.0), dict(starting_cash=50000.0),
                                      dict(ignore_first_bars=0)], ids=lambda d: next(iter(d)))
def test_run_strategy_dropin_config_options(override):
    daily, minute = fb.find_dat_files("@ES", DATA)
    cfg = RunConfig(dat_path=daily, strategy_params=dict(fast_period=10, slow_period=50, atr_period=14, s=0.5, x=0.8, dir=2),
                    slippage_xlsx=None, use_lookinsidebar=True, lookinsidebar_minute_data_dir=minute.parent, output_mode="daily_pnl",
                    **override)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = original_run_strategy(cfg)
    n = fb.run_strategy(cfg)
    cols = ["open", "high", "low", "close", "position", "cash", "equity", "bar_pnl"]
    pd.testing.assert_frame_equal(o["bars"][cols], n["bars"][cols], check_exact=True)
    pd.testing.assert_frame_equal(o["trades"], n["trades"], check_exact=True)
    pd.testing.assert_series_equal(o["daily_pnl"], n["daily_pnl"], check_exact=True)
    pd.testing.assert_frame_equal(o["signals"], n["signals"], check_exact=True)
    compare_summary(o["summary"], n["summary"])


@pytest.mark.skipif(not _have("@ES"), reason="data/ folder not present")
def test_real_data_loader_matches_original_loader():
    from alib.strategy_runner import _load_dat
    from alib.execution_engine_lookinsidebar import _load_minute_ohlc_from_dat
    daily, minute = fb.find_dat_files("@ES", DATA)
    md = fb.load_dat(daily, minute)
    ohlc, sym, bpv, tick = _load_dat(daily)
    assert (md.symbol, md.big_point_value, md.tick_size) == (sym, bpv, tick)
    assert np.array_equal(md.ts, ohlc.index.as_unit("ns").asi8)
    for k in ("open", "high", "low", "close"):
        assert np.array_equal(getattr(md, k), ohlc[k].to_numpy())
    m = _load_minute_ohlc_from_dat(minute)
    assert np.array_equal(md.mts, m.index.as_unit("ns").asi8)
    assert np.array_equal(md.mlow, m["low"].to_numpy())


@pytest.mark.skipif(not _have("@ES"), reason="data/ folder not present")
def test_real_data_sweep_matches_original():
    daily, minute = fb.find_dat_files("@ES", DATA)
    md = fb.load_dat(daily, minute)
    grid = fb.param_grid(fast_period=[5, 20], slow_period=[40, 100], atr_period=[14], s=[0.3, 2.0], x=[0.35, 3.0], dir=[2])
    tbl = fb.sweep(md, grid)
    for k in range(len(grid)):
        p = {c: (int(grid.iloc[k][c]) if c not in ("s", "x", "risk_dollars") else float(grid.iloc[k][c])) for c in grid.columns}
        cfg = RunConfig(dat_path=daily, strategy_params=p, slippage_xlsx=None, use_lookinsidebar=True,
                        lookinsidebar_minute_data_dir=minute.parent, output_mode="daily_pnl")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o = original_run_strategy(cfg)
        t = tbl.iloc[k]
        assert t.fills == o["summary"]["fills"]
        assert t.ending_equity == o["summary"]["ending_equity"]
        assert t.ambiguous == o["summary"]["lookinsidebar_ambiguous_bars"]
        assert t.max_drawdown == drawdown(o["bars"], 0.0)
        assert t.sharpe == pytest.approx(annualized_sharpe_from_daily_pnl(o["daily_pnl"]), rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------------------------------------ self-containment + costs
def _write_minimal_xlsx(path: Path, rows):
    """A hand-made .xlsx (shared strings + one sheet) with (symbol, cost) rows; enough for the project's own reader."""
    import zipfile
    strings, cells = [], []
    for r, (sym, cost) in enumerate(rows, start=1):
        strings.append(sym)
        cells.append(f'<row r="{r}"><c r="A{r}" t="s"><v>{len(strings) - 1}</v></c><c r="B{r}"><v>{cost}</v></c></row>')
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>' + "".join(cells) + "</sheetData></worksheet>")


SLIPPAGE_ROWS = [("@ES", 4.25), ("CL", 7.5), ("@TY", 2.0), ("symbol-with dash", 1.5)]


@pytest.fixture(scope="module")
def slippage_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("slip")
    files = {"handmade": d / "slippage_handmade.xlsx"}
    _write_minimal_xlsx(files["handmade"], SLIPPAGE_ROWS)
    try:
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["symbol", "cost"])                    # header row: the reader skips non-numeric costs
        for row in SLIPPAGE_ROWS:
            ws.append(list(row))
        files["openpyxl"] = d / "slippage_openpyxl.xlsx"
        wb.save(files["openpyxl"])
    except ImportError:
        pass
    return files


@pytest.mark.parametrize("kind", ["handmade", "openpyxl"])
def test_cost_reader_is_identical_to_the_original(slippage_files, kind):
    from alib import execution_engine as orig
    if kind not in slippage_files:
        pytest.skip("openpyxl not installed")
    path = slippage_files[kind]
    mine = fb.load_slippage_by_symbol(path)
    assert mine == orig.load_slippage_by_symbol(path)
    if kind == "handmade":
        assert mine["@ES"] == 4.25
    else:
        # openpyxl >= 3.1 writes text as inline strings, which the original reader does not read either (it returns {}); files saved
        # by Excel use shared strings and work. fastbt keeps the original's behaviour exactly.
        assert mine == {}
    for sym in ("@ES", "ES", "es", "@es", "CL", "@CL", "@TY", "TY", "symbol-with dash", "SYMBOLWITHDASH", "NQ", "@NQ", ""):
        assert fb.resolve_cost_per_contract(sym, mine) == orig.resolve_cost_per_contract(sym, mine), sym
        assert fb.cost_for_symbol(path, sym) == orig.resolve_cost_per_contract(sym, orig.load_slippage_by_symbol(path)), sym
    assert fb.load_slippage_by_symbol(path.with_name("missing.xlsx")) == {} == orig.load_slippage_by_symbol(path.with_name("missing.xlsx"))
    assert fb.cost_for_symbol(None, "@ES") is None and fb.resolve_cost_per_contract("@ES", {}) is None


@pytest.mark.skipif(not _have("@ES"), reason="data/ folder not present")
def test_run_strategy_dropin_with_slippage_file(slippage_files):
    daily, minute = fb.find_dat_files("@ES", DATA)
    cfg = RunConfig(dat_path=daily, strategy_params=dict(fast_period=10, slow_period=50, atr_period=14, s=0.5, x=0.8, dir=2),
                    slippage_xlsx=slippage_files["handmade"], use_lookinsidebar=True, lookinsidebar_minute_data_dir=minute.parent,
                    output_mode="daily_pnl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = original_run_strategy(cfg)
    n = fb.run_strategy(cfg)
    assert o["summary"]["cost_per_contract"] == 4.25 and n["summary"]["cost_per_contract"] == 4.25
    cols = ["open", "high", "low", "close", "position", "cash", "equity", "bar_pnl"]
    pd.testing.assert_frame_equal(o["bars"][cols], n["bars"][cols], check_exact=True)
    pd.testing.assert_frame_equal(o["trades"], n["trades"], check_exact=True)
    pd.testing.assert_series_equal(o["daily_pnl"], n["daily_pnl"], check_exact=True)
    compare_summary(o["summary"], n["summary"])
    assert n["summary"]["total_commission"] > 0


def test_missing_symbol_in_slippage_file_warns_and_uses_zero(slippage_files, syn):
    """A workbook without the symbol -> 0.0 cost and the original's warning text."""
    from fastbt.compat import _cost_per_contract
    cfg = type("C", (), {"slippage_xlsx": slippage_files["handmade"]})()
    with pytest.warns(UserWarning, match=r"No slippage\+commission found for symbol=@NQ"):
        assert _cost_per_contract(cfg, "@NQ") == 0.0
    assert _cost_per_contract(type("C", (), {"slippage_xlsx": None})(), "@NQ") == 0.0


def test_fastbt_imports_nothing_from_the_original_bundle():
    """Static check: no fastbt module imports alib / strategies / read_ts / experiment code."""
    import ast
    forbidden = {"alib", "strategies", "read_ts", "common", "experiment", "kernel_bench"}
    for f in (ROOT / "fastbt").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
            for name in names:
                assert name.split(".")[0] not in forbidden, f"{f.name} imports {name}"


def test_fastbt_runs_when_copied_alone(tmp_path):
    """Dynamic check: copy ONLY the fastbt folder somewhere else, import it in a clean interpreter and run a backtest + sweep
    (numba JIT disabled so the check is quick; this also verifies the NUMBA_DISABLE_JIT=1 claim in the README)."""
    import os
    import shutil
    import subprocess
    shutil.copytree(ROOT / "fastbt", tmp_path / "fastbt", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    script = """
import sys
sys.path.insert(0, r"__TMP__")
import numpy as np, fastbt as fb
rng = np.random.default_rng(1); n = 400
c = 100 + np.cumsum(rng.normal(0, 1, n)); o = np.r_[c[0], c[:-1]]
ts = (np.arange(n, dtype=np.int64) + 1) * 86_400_000_000_000
md = fb.MarketData.from_arrays(ts, o, np.maximum(o, c) + .5, np.minimum(o, c) - .5, c, tick_size=.25, big_point_value=50.)
r = fb.backtest(md, fb.DualMACross(fast_period=5, slow_period=20, atr_period=10, s=1, x=2), ignore_first_bars=30)
t = fb.sweep(md, fb.param_grid(fast_period=[3, 5], slow_period=[20], atr_period=[10], s=[1], x=[2]), ignore_first_bars=30)
assert len(r.trades) > 0 and len(t) == 2 and abs(r.summary["net_pnl"] - r.bars["equity"].iloc[-1]) < 1e-9
bad = [m for m in ("alib", "strategies", "read_ts", "common") if m in sys.modules]
assert not bad, bad
print("OK", fb.__file__)
""".replace("__TMP__", str(tmp_path))
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    res = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=300)
    assert res.returncode == 0 and res.stdout.startswith("OK"), res.stdout + res.stderr
