"""idrectifier - make ID cards and luggage tags photographed in harsh sun readable."""

from .pipeline import RectifyResult, rectify_image

__all__ = ["rectify_image", "RectifyResult"]
__version__ = "1.0.0"
