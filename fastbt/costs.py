"""Transaction costs: read ``slippage.xlsx`` (symbol -> cost per contract) without any third-party Excel library.

``load_slippage_by_symbol`` and ``resolve_cost_per_contract`` are copies of the functions of the same name in the original
bundle's ``alib/execution_engine.py`` (same parsing, same symbol matching), so that fastbt does not depend on ``alib``.
``tests/test_fastbt.py`` checks that the two implementations return identical results.
"""
from __future__ import annotations

import re
import threading
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

__all__ = ["load_slippage_by_symbol", "resolve_cost_per_contract", "cost_for_symbol"]

_CACHE: dict = {}
_LOCK = threading.Lock()


def load_slippage_by_symbol(path: str | Path) -> dict[str, float]:
    """First two columns of the first sheet of an .xlsx file as {symbol: cost}; {} if the file does not exist."""
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    out: dict[str, float] = {}
    xlsx_path = Path(path)
    if not xlsx_path.exists():
        return out

    with zipfile.ZipFile(xlsx_path) as workbook:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            shared_strings_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            for item in shared_strings_root.findall("a:si", ns):
                texts = [node.text or "" for node in item.iterfind(".//a:t", ns)]
                shared_strings.append("".join(texts))
        sheet_root = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        for row in sheet_root.findall(".//a:row", ns):
            values: list[str] = []
            for cell in row.findall("a:c", ns):
                value_node = cell.find("a:v", ns)
                if value_node is None:
                    values.append("")
                    continue
                if cell.get("t") == "s" and shared_strings:
                    values.append(shared_strings[int(value_node.text)])
                else:
                    values.append(value_node.text or "")
            if len(values) < 2:
                continue
            symbol = str(values[0]).strip()
            if not symbol:
                continue
            try:
                out[symbol] = float(values[1])
            except (TypeError, ValueError):
                continue
    return out


def _norm_symbol(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", value or "").upper()


def resolve_cost_per_contract(symbol: str, slippage_by_symbol: dict[str, float]) -> float | None:
    """Cost for ``symbol`` ('@ES', 'ES', 'es' ... all match), or None when the symbol is not in the table."""
    if not slippage_by_symbol:
        return None
    normalized = {_norm_symbol(k): float(v) for k, v in slippage_by_symbol.items()}
    for key in [symbol, f"@{symbol}", symbol.replace("@", "")]:
        if key in slippage_by_symbol:
            return float(slippage_by_symbol[key])
        nk = _norm_symbol(key)
        if nk in normalized:
            return float(normalized[nk])
    return None


def cost_for_symbol(xlsx_path: str | Path | None, symbol: str) -> float | None:
    """Cost per contract of ``symbol`` from a slippage workbook (cached by path / mtime / size); None if there is no file or no entry."""
    if xlsx_path is None or not Path(xlsx_path).exists():
        return None
    p = Path(xlsx_path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    with _LOCK:
        table = _CACHE.get(key)
    if table is None:
        table = load_slippage_by_symbol(p)
        with _LOCK:
            _CACHE[key] = table
            while len(_CACHE) > 2:
                _CACHE.pop(next(iter(_CACHE)))
    return resolve_cost_per_contract(symbol, table)
