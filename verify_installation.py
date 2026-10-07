"""Run the bundled behavioral tests without accessing market data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    import pytest
    import alib.strategy_runner as strategy_runner
    import post_optimization_review
    assert Path(strategy_runner.__file__).resolve().is_relative_to(ROOT)
    assert Path(post_optimization_review.__file__).resolve().is_relative_to(ROOT)
    return pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / "tests")])


if __name__ == "__main__":
    raise SystemExit(main())
