"""lanedet - classical, explainable lane detection with lane-departure warning."""

from .config import Config
from .pipeline import FrameResult, LaneDetector

__all__ = ["Config", "LaneDetector", "FrameResult"]
__version__ = "1.0.0"
