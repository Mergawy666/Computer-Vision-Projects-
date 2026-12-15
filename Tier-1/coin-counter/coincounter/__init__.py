"""coincounter - count and sort Egyptian coins from one overhead photo (classical CV)."""

from .coins import DEFAULT_TABLE, CoinType, load_table
from .config import Config
from .pipeline import CalibrationError, CoinCounter, CountResult

__all__ = ["CoinCounter", "CountResult", "Config", "CoinType", "DEFAULT_TABLE", "load_table", "CalibrationError"]
__version__ = "1.0.0"
