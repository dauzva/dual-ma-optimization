"""Strategy parameters (validated exactly like the original ``generateDualMACrossSignals``)."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

# column order of the parameter matrix handed to the numba kernels
PARAM_COLUMNS = ("dir", "fast_period", "slow_period", "atr_period", "s", "x", "poz", "qty_atr_period", "risk_dollars")


def validate_params(*, fast_period, slow_period, atr_period, s, x, dir, poz, qty_atr_period, risk_dollars) -> None:
    for name, value in (("fast_period", fast_period), ("slow_period", slow_period),
                        ("atr_period", atr_period), ("qty_atr_period", qty_atr_period)):
        if not math.isfinite(value) or int(value) != value or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period.")
    if dir not in (0, 1, 2):
        raise ValueError("dir must be 0 (short), 1 (long), or 2 (both).")
    for name, value in (("s", s), ("x", x)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not math.isfinite(risk_dollars) or risk_dollars <= 0:
        raise ValueError("risk_dollars must be finite and positive.")
    if not math.isfinite(poz) or int(poz) != poz:
        raise ValueError("poz must be an integer.")


@dataclass(frozen=True)
class DualMACross:
    """Dual simple-moving-average cross with ATR-anchored stop / target brackets.

    A bullish/bearish cross enters long/short (``dir``: 0 = short only, 1 = long only, 2 = both).  Orders fill at the next
    open.  ``s`` / ``x`` are the stop / target distances in ATR multiples (0 disables that leg).  ``poz == -2`` sizes
    positions as ``floor(risk_dollars / (ATR(qty_atr_period) * big_point_value) + 1)`` contracts, any other value is a
    fixed ``max(1, |poz|)`` contracts.  Defaults are those of the original function.
    """
    fast_period: int = 20
    slow_period: int = 60
    atr_period: int = 20
    s: float = 2.0
    x: float = 3.0
    dir: int = 2
    poz: int = -2
    qty_atr_period: int = 50
    risk_dollars: float = 10000.0

    def __post_init__(self):
        validate_params(**self.as_dict())

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def as_row(self) -> np.ndarray:
        d = self.as_dict()
        return np.array([d[c] for c in PARAM_COLUMNS], dtype=np.float64)

    @classmethod
    def from_params(cls, params: dict) -> "DualMACross":
        """From a parameter dict as used by the original runner (extra keys such as big_point_value/tick_size are ignored)."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in params.items() if k in names})
