"""fruitsizer - measure and grade fruit from one photo with a bank card in it (classical CV)."""

from .config import PROFILES, Config, RipenessProfile
from .pipeline import CalibrationError, FruitSizer, SizeResult

__all__ = ["FruitSizer", "SizeResult", "Config", "RipenessProfile", "PROFILES", "CalibrationError"]
__version__ = "1.0.0"
