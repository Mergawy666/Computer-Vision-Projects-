"""docscan - turn angled phone photos of documents and ID cards into flat scans."""

from .pipeline import ScanResult, scan_image

__all__ = ["scan_image", "ScanResult"]
__version__ = "1.0.0"
