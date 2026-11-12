"""Market data container + a numpy-only reader for the project's ``A_OHLCV_*.dat`` files.

``MarketData`` holds the daily bars and (optionally) the 1-minute bars as contiguous numpy arrays, plus the
instrument constants.  The look-inside windows (which minute bars belong to which daily bar) are computed once here,
not per strategy.
"""
from __future__ import annotations

import re
import struct
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["MarketData", "read_dat", "load_dat", "load_symbol", "find_dat_files"]


@dataclass(frozen=True, eq=False)
class MarketData:
    symbol: str
    tick_size: float
    big_point_value: float
    ts: np.ndarray            # int64, ns since epoch, one per daily bar (strictly increasing)
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    tr: np.ndarray            # true range
    mts: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))   # 1-minute bars (look-inside data)
    mopen: np.ndarray = field(default_factory=lambda: np.empty(0))
    mhigh: np.ndarray = field(default_factory=lambda: np.empty(0))
    mlow: np.ndarray = field(default_factory=lambda: np.empty(0))
    win_start: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))   # minute-bar window [start, end) of each daily bar
    win_end: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    index_unit: str = "ns"    # resolution of the DatetimeIndex of result frames (ns for .dat files; kept from a DataFrame input)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_arrays(cls, ts, open, high, low, close, *, tick_size: float, big_point_value: float, symbol: str = "UNKNOWN",
                    minute_ts=None, minute_open=None, minute_high=None, minute_low=None, index_unit: str = "ns") -> "MarketData":
        ts = np.ascontiguousarray(ts, dtype=np.int64)
        o, h, l, c = (np.ascontiguousarray(a, dtype=np.float64) for a in (open, high, low, close))
        if not (len(ts) == len(o) == len(h) == len(l) == len(c)):
            raise ValueError("ts/open/high/low/close must have the same length")
        if len(ts) < 2:
            raise ValueError("need at least 2 bars")
        if not np.all(np.diff(ts) > 0):
            raise ValueError("daily timestamps must be strictly increasing (sorted, no duplicates)")
        if not (np.isfinite(o).all() and np.isfinite(h).all() and np.isfinite(l).all() and np.isfinite(c).all()):
            raise ValueError("daily OHLC contains NaN/inf; clean the data first")
        if tick_size <= 0 or big_point_value <= 0:
            raise ValueError("tick_size and big_point_value must be positive")
        tr = np.abs(h - l)
        tr[1:] = np.maximum(tr[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        if minute_ts is None:
            mts = np.empty(0, np.int64)
            mo = mh = ml = np.empty(0)
            ws = we = np.zeros(len(ts), np.int64)
        else:
            mts = np.ascontiguousarray(minute_ts, dtype=np.int64)
            mo, mh, ml = (np.ascontiguousarray(a, dtype=np.float64) for a in (minute_open, minute_high, minute_low))
            ok = np.isfinite(mo) & np.isfinite(mh) & np.isfinite(ml)           # same cleaning as the original minute loader
            if not ok.all():
                mts, mo, mh, ml = mts[ok], mo[ok], mh[ok], ml[ok]
            if len(mts) > 1 and not np.all(np.diff(mts) >= 0):
                order = np.argsort(mts, kind="stable")
                mts, mo, mh, ml = mts[order], mo[order], mh[order], ml[order]
            we = np.searchsorted(mts, ts, side="right").astype(np.int64)      # minute bars in (previous daily ts, ts]
            ws = np.concatenate(([0], we[:-1])).astype(np.int64)
        return cls(str(symbol), float(tick_size), float(big_point_value), ts, o, h, l, c, tr, mts, mo, mh, ml, ws, we, index_unit)

    @classmethod
    def from_dataframe(cls, ohlc: pd.DataFrame, *, tick_size: float, big_point_value: float, symbol: str = "UNKNOWN",
                       minute: pd.DataFrame | None = None) -> "MarketData":
        """From DataFrames with a DatetimeIndex and open/high/low/close columns (``minute`` = the 1-minute bars, optional)."""
        def prep(df):
            if not isinstance(df.index, pd.DatetimeIndex):
                raise TypeError("index must be a DatetimeIndex")
            df = df.sort_index()
            return (np.ascontiguousarray(df.index.as_unit("ns").asi8),
                    *(pd.to_numeric(df[k], errors="coerce").to_numpy(dtype=np.float64) for k in ("open", "high", "low", "close")))
        ts, o, h, l, c = prep(ohlc)
        kw = {}
        if minute is not None:
            mts, mo, mh, ml, _ = prep(minute)
            kw = dict(minute_ts=mts, minute_open=mo, minute_high=mh, minute_low=ml)
        return cls.from_arrays(ts, o, h, l, c, tick_size=tick_size, big_point_value=big_point_value, symbol=symbol,
                               index_unit=ohlc.index.unit, **kw)

    # ------------------------------------------------------------------ views
    @property
    def n(self) -> int:
        return len(self.ts)

    @property
    def has_minute(self) -> bool:
        return len(self.mts) > 0

    def datetimes(self, ts_ns: np.ndarray, name: str | None = "timestamp") -> pd.DatetimeIndex:
        """int64 ns timestamps -> DatetimeIndex in this data's own resolution."""
        return pd.DatetimeIndex(np.asarray(ts_ns, dtype=np.int64).view("datetime64[ns]"), name=name).as_unit(self.index_unit)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.datetimes(self.ts)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"open": self.open, "high": self.high, "low": self.low, "close": self.close}, index=self.index)

    def slice(self, start=None, end=None) -> "MarketData":
        """The daily bars with ``start <= timestamp < end`` (either may be None) and the minute bars that belong to them.
        Look-inside windows are unchanged, so a strategy sees exactly the data it would see in the full history up to ``end``."""
        i0 = 0 if start is None else int(np.searchsorted(self.ts, pd.Timestamp(start).as_unit("ns").value, side="left"))
        i1 = self.n if end is None else int(np.searchsorted(self.ts, pd.Timestamp(end).as_unit("ns").value, side="left"))
        if i1 - i0 < 2:
            raise ValueError("slice leaves fewer than 2 daily bars")
        if self.has_minute:
            m0, m1 = int(self.win_start[i0]), int(self.win_end[i1 - 1])
            mts, mo, mh, ml = self.mts[m0:m1], self.mopen[m0:m1], self.mhigh[m0:m1], self.mlow[m0:m1]
            ws, we = self.win_start[i0:i1] - m0, self.win_end[i0:i1] - m0
        else:
            mts, mo, mh, ml = self.mts, self.mopen, self.mhigh, self.mlow
            ws, we = self.win_start[i0:i1], self.win_end[i0:i1]
        return replace(self, ts=self.ts[i0:i1], open=self.open[i0:i1], high=self.high[i0:i1], low=self.low[i0:i1],
                       close=self.close[i0:i1], tr=self.tr[i0:i1], mts=mts, mopen=mo, mhigh=mh, mlow=ml,
                       win_start=np.ascontiguousarray(ws), win_end=np.ascontiguousarray(we))

    def without_minute(self) -> "MarketData":
        """The same daily data with no look-inside (1-minute) data attached."""
        e = np.empty(0)
        z = np.zeros(self.n, np.int64)
        return replace(self, mts=np.empty(0, np.int64), mopen=e, mhigh=e, mlow=e, win_start=z, win_end=z)

    def __repr__(self) -> str:
        span = f"{self.index[0].date()} .. {self.index[-1].date()}" if self.n else "empty"
        return (f"MarketData({self.symbol}, {self.n:,} daily bars [{span}], "
                f"{len(self.mts):,} minute bars, tick={self.tick_size}, bpv={self.big_point_value})")


# ---------------------------------------------------------------------------------------------- .dat files
def read_dat(path) -> dict:
    """Read one ``A_OHLCV_*.dat`` file with numpy only (same format and time conversion as the project's ``read_ts``)."""
    raw = Path(path).read_bytes()
    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, raw, pos)
        pos += size
        return v if len(v) > 1 else v[0]

    def string():
        nonlocal pos
        n = take("<i")
        s = raw[pos:pos + n].decode("ascii")
        pos += n
        return s

    ones, fmt_type = take("<ii")
    if ones != 1111111111 or fmt_type != 3:
        raise ValueError(f"{path}: unsupported .dat format")
    tick, bpv = take("<dd")
    country, exchange, symbol, description, interval_type = string(), string(), string(), string(), string()
    span = take("<i")
    tz, session = string(), string()
    rec = np.frombuffer(raw, dtype=np.dtype([("date", "<f8"), ("open", "<f8"), ("high", "<f8"), ("low", "<f8"),
                                              ("close", "<f8"), ("volume", "<f8")]), offset=pos)
    ts = np.rint((rec["date"] - 25569.0) * 24 * 60 * 60).astype(np.int64) * 1_000_000_000      # Excel serial date -> ns
    return dict(symbol=symbol, tick_size=float(tick), big_point_value=float(bpv), session=session, interval_span=span,
                ts=ts, open=rec["open"].copy(), high=rec["high"].copy(), low=rec["low"].copy(), close=rec["close"].copy())


_CACHE: dict = {}
_LOCK = threading.Lock()


def load_dat(daily_path, minute_path=None, *, use_cache: bool = True) -> MarketData:
    """Load daily (+ optional 1-minute) ``.dat`` files into a :class:`MarketData` (cached by path/mtime/size)."""
    daily_path = Path(daily_path)
    mp = Path(minute_path) if minute_path is not None else None

    def stamp(p):
        s = p.stat()
        return (str(p.resolve()), s.st_mtime_ns, s.st_size)

    key = (stamp(daily_path), stamp(mp) if mp is not None else None)
    if use_cache:
        with _LOCK:
            hit = _CACHE.get(key)
        if hit is not None:
            return hit
    d = read_dat(daily_path)
    kw = {}
    if mp is not None:
        m = read_dat(mp)
        kw = dict(minute_ts=m["ts"], minute_open=m["open"], minute_high=m["high"], minute_low=m["low"])
    md = MarketData.from_arrays(d["ts"], d["open"], d["high"], d["low"], d["close"], tick_size=d["tick_size"],
                                big_point_value=d["big_point_value"], symbol=d["symbol"], **kw)
    if use_cache:
        with _LOCK:
            _CACHE[key] = md
            while len(_CACHE) > 4:
                _CACHE.pop(next(iter(_CACHE)))
    return md


def find_dat_files(symbol: str, data_dir="data") -> tuple[Path, Path | None]:
    """Locate ``<data_dir>/1440min/A_OHLCV_<symbol>_minutes_1440_<session>.dat`` and its 1-minute companion (or None)."""
    data_dir = Path(data_dir)
    daily = sorted((data_dir / "1440min").glob(f"A_OHLCV_{symbol}_minutes_1440_*.dat"))
    if len(daily) != 1:
        raise FileNotFoundError(f"expected exactly one daily file for {symbol} in {data_dir / '1440min'}, found {daily}")
    m = re.match(r"A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat$", daily[0].name)
    minute = data_dir / "1min" / f"A_OHLCV_{symbol}_minutes_1_{m.group(3)}.dat" if m else None
    return daily[0], (minute if minute is not None and minute.exists() else None)


def load_symbol(symbol: str, data_dir="data", *, minute: bool = True) -> MarketData:
    daily, mpath = find_dat_files(symbol, data_dir)
    return load_dat(daily, mpath if minute else None)
