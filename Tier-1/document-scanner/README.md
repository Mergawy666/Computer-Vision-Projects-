# 📄 docscan — Automatic Document & ID Scanner

Turn a phone photo of a page or ID card, taken at an angle, into a flat, clean, "scanned" image — the CamScanner problem — using **only classical computer vision** (OpenCV + NumPy, no deep learning, no GPU).

![demo](results/demo_synthetic.jpg)

> The figure above is generated from a synthetic test photo so the repo works out of the box.
> Replace it with your own results: `python scripts/make_demo.py data/samples/your_photo.jpg`

## Features

- **Automatic corner detection** — Canny edges → contours → 4-point polygon
- **Hough-line fallback** — intersects the four page borders when contours break (rounded corners, gaps in the edge)
- **Manual mode** — click the 4 corners yourself when the background is hard
- **Perspective rectification** — homography + `warpPerspective`
- **Scan styles** — `bw` (adaptive threshold), `gray`, `color`, all with shadow removal
- **Page-size presets** — force `a4`, `letter` or `id` (ID-1 card) proportions
- **Batch mode** — process a whole folder and merge into one PDF
- **Searchable PDF** (optional) — OCR text layer via Tesseract, including Arabic

## How it works

```
photo ─► resize ─► gray + blur ─► Canny (auto thresholds) ─► dilate/close
      ─► findContours ─► approxPolyDP (4 corners?) ─► order TL,TR,BR,BL
      ─► getPerspectiveTransform ─► warpPerspective
      ─► shadow removal (background division) ─► adaptiveThreshold
```

1. **Edges.** The image is downscaled to 800 px tall, blurred, and run through Canny. Thresholds come from the image median, so one setting works across light and dark photos.
2. **Corners.** The largest contours are simplified with `approxPolyDP`; the first convex 4-gon covering ≥15% of the frame wins. Backups: an Otsu-threshold mask (white paper on a darker desk), then the Hough detector.
3. **Ordering.** Points are sorted TL/TR/BR/BL using the sum / difference trick.
4. **Homography.** Output width/height come from the longest opposite edges; `getPerspectiveTransform` + `warpPerspective` flatten the page.
5. **Clean-up.** Uneven lighting is removed by dividing the image by a morphologically estimated background, then a Gaussian adaptive threshold produces crisp black text on white.

## Installation

```bash
git clone https://github.com/<your-username>/document-scanner.git
cd document-scanner
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional (searchable PDFs): `pip install -r requirements-ocr.txt` and install the [Tesseract](https://github.com/tesseract-ocr/tesseract) binary (plus the `ara` language pack for Arabic).

## Usage

```bash
# one photo -> flat scan
python -m docscan data/samples/synthetic_page.jpg -o output/page.png

# ID card, correct proportions
python -m docscan data/samples/synthetic_id.jpg --aspect id --mode color

# whole folder -> images + one PDF, with debug images of every step
python -m docscan data/samples -o output --pdf output/notes.pdf --debug

# searchable Arabic + English PDF
python -m docscan my_photos/ --pdf output/book.pdf --ocr --lang ara+eng

# click the corners yourself (needs a display)
python -m docscan hard_photo.jpg --method manual
```

| Option | Meaning |
|---|---|
| `--mode bw\|gray\|color` | scan style (default `bw`) |
| `--method auto\|contour\|hough\|manual` | corner detection (default `auto`) |
| `--aspect a4\|letter\|id\|<ratio>` | force output proportions |
| `--pdf FILE` / `--ocr` / `--lang` | combined PDF, optional OCR layer |
| `--debug` | save edges / outline / warped images to `output/debug/` |

Use it from Python:

```python
import cv2
from docscan import scan_image

result = scan_image(cv2.imread("photo.jpg"), mode="bw")
cv2.imwrite("scan.png", result.final)
print(result.corners, result.method)
```

## Project structure

```
docscan/
├── detect.py      # contour + Hough corner detection, manual selection
├── geometry.py    # point ordering, line intersection
├── warp.py        # four-point homography, aspect presets
├── enhance.py     # shadow removal, adaptive threshold
├── pipeline.py    # scan_image(): detect -> warp -> enhance
├── pdf.py         # multi-page / searchable PDF
├── cli.py         # command line interface
└── synthetic.py   # synthetic test photos with known ground truth
tests/             # pytest suite
scripts/make_demo.py
data/samples/      # small sample images (keep your own big sets out of git)
results/           # figures used in this README
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build synthetic photos with *known* corners and check that detection lands within a few pixels, that warping keeps the right orientation and aspect, that `bw` output is truly binary, and that a blank image falls back gracefully.

## Limitations

- **Unknown aspect ratio.** A homography alone cannot recover the real page proportions from one photo; the output size is estimated from edge lengths. Use `--aspect a4|id` for exact proportions.
- **Low contrast.** White paper on a white table has no edge to find — use `--method manual`.
- **Curved pages** (open books) are not flattened; that needs dewarping, a possible future extension.
- Pages that fill the whole frame fall back to the full image.

## Roadmap

- [ ] Evaluate on a 30–50 photo set and report corner-detection success rate
- [ ] Book-page dewarping
- [ ] Auto-rotate pages using text orientation
- [ ] Simple web / Streamlit front end

## License

MIT — see [LICENSE](LICENSE).
