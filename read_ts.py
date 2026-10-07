from __future__ import annotations

import glob
import struct
from typing import List

import numpy as np
import pandas as pd


class mdata:
    tick_size = None
    big_point_value = None
    country = None
    exchange = None
    symbol = None
    description = None
    interval_type = None
    interval_span = None
    time_zone = None
    session = None
    data = None

    def __repr__(self):
        return str((self.symbol, self.interval_type, self.interval_span, self.data.shape))


def read_ts_ohlcv_dat_one_stream(byte_stream) -> mdata:
    def read_string(f):
        sz = struct.unpack("i", f.read(4))[0]
        return f.read(sz).decode("ascii")

    d = mdata()
    f = byte_stream
    ones, type_format = struct.unpack("ii", f.read(8))
    if ones != 1111111111:
        raise ValueError("format not supported, expected header marker 1111111111")
    if type_format != 3:
        raise ValueError("type_format not supported, expected 3")
    d.tick_size = struct.unpack("d", f.read(8))[0]
    d.big_point_value = struct.unpack("d", f.read(8))[0]
    d.country = read_string(f)
    d.exchange = read_string(f)
    d.symbol = read_string(f)
    d.description = read_string(f)
    d.interval_type = read_string(f)
    d.interval_span = struct.unpack("i", f.read(4))[0]
    d.time_zone = read_string(f)
    d.session = read_string(f)

    dt = np.dtype(
        [
            ("date", "f8"),
            ("open", "f8"),
            ("high", "f8"),
            ("low", "f8"),
            ("close", "f8"),
            ("volume", "f8"),
        ]
    )
    z = f.read()
    data = pd.DataFrame.from_records(np.frombuffer(z, dtype=dt))
    arr = ((data["date"] - 25569) * 24 * 60 * 60).round(0).astype(np.int64) * 1000000000
    data.insert(0, "datetime", pd.to_datetime(arr))
    del data["date"]
    d.data = data
    return d


def read_ts_ohlcv_dat_one(fname) -> mdata:
    with open(fname, "rb") as f:
        return read_ts_ohlcv_dat_one_stream(f)


def read_ts_ohlcv_dat(fnames) -> List[mdata]:
    out: List[mdata] = []
    for name in glob.glob(fnames):
        out.append(read_ts_ohlcv_dat_one(name))
    return out
