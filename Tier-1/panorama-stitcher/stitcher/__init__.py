"""stitcher - N-image panorama stitching with classical computer vision."""

from .config import Config
from .stitch import StitchError, Stitcher, StitchResult

__all__ = ["Config", "Stitcher", "StitchResult", "StitchError"]
__version__ = "1.0.0"
