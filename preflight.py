"""Validate the real-data inputs before starting a long optimization."""
from pathlib import Path
import re


def check_inputs(config) -> None:
    if config.STRATEGY != "dual_ma_cross":
        raise ValueError("This package supports only dual_ma_cross.")
    files = sorted(Path(config.DATA_DIR).glob(config.PATTERN))
    if not files:
        raise FileNotFoundError(f"No market files in {config.DATA_DIR}. See README.md or run demo.py.")
    if len(files) != config.EXPECTED_SYMBOLS_PER_DIR:
        raise ValueError(f"Found {len(files)} symbols; set EXPECTED_SYMBOLS_PER_DIR to this count (currently {config.EXPECTED_SYMBOLS_PER_DIR}).")
    missing = []
    currencies = set()
    for path in files:
        match = re.fullmatch(r"A_OHLCV_(.+)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat", path.name)
        if match is None:
            raise ValueError(f"Unexpected data filename: {path.name}")
        symbol, _, session = match.groups()
        if config.USE_LOOKINSIDEBAR:
            minute_dir = Path(config.LOOKINSIDEBAR_MINUTE_DATA_DIR or path.parent.parent / "1min")
            minute = minute_dir / f"A_OHLCV_{symbol}_minutes_1_{session}.dat"
            if not minute.is_file():
                missing.append(str(minute))
        if symbol.lstrip("@").startswith(("LJ", "LZ")):
            currencies.add("GBPUSD")
        elif symbol in {"@FDAX", "@FESX", "@FGBL", "@FGBM", "@FGBX=105XC"}:
            currencies.add("EURUSD")
    if config.CONVERT_NONUSD_TO_USD:
        fx_root = Path(config.FX_DATA_ROOT or Path(config.DATA_DIR).parent)
        for pair in currencies:
            fx = fx_root / "1min" / f"A_OHLCV_{pair}_minutes_1.dat"
            if not fx.is_file():
                missing.append(str(fx))
    if config.SLIPPAGE_XLSX and not Path(config.SLIPPAGE_XLSX).is_file():
        missing.append(str(config.SLIPPAGE_XLSX))
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    print(f"Input files checked: {len(files)} symbols; look-inside-bar={config.USE_LOOKINSIDEBAR}.")
