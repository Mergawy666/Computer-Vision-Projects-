"""Combine scanned pages into a (optionally searchable) PDF."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

import cv2
from PIL import Image


def _to_pil(img) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def save_pdf(pages: Sequence, out_path: str | Path, ocr: bool = False, lang: str = "eng") -> Path:
    """Write ``pages`` (numpy images) to one PDF.

    With ``ocr=True`` an invisible text layer is added through Tesseract, which
    makes the PDF searchable / selectable. Needs the ``tesseract`` binary plus
    ``pip install pytesseract pypdf``. For Arabic use ``lang="ara"`` (or
    ``"ara+eng"``) with the Arabic language data installed.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not pages:
        raise ValueError("No pages to write.")

    if not ocr:
        pil = [_to_pil(p).convert("RGB") for p in pages]
        pil[0].save(out_path, "PDF", resolution=200.0, save_all=True, append_images=pil[1:])
        return out_path

    try:
        import pytesseract
        from pypdf import PdfWriter
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("OCR needs: pip install pytesseract pypdf (and the tesseract binary)") from e

    writer = PdfWriter()
    for p in pages:
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(_to_pil(p), extension="pdf", lang=lang)
        writer.append(io.BytesIO(pdf_bytes))
    with open(out_path, "wb") as f:
        writer.write(f)
    return out_path
