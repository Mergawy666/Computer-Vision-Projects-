# 📄 docscan — Automatic Document & ID Scanner

Turn a phone photo of a page or ID card, taken at an angle, into a flat, clean, "scanned" image — the CamScanner problem — using **only classical computer vision** (OpenCV + NumPy, no deep learning, no GPU).

## Results on real photos

Four handheld phone photos of one handwritten page on a dark desk mat, at four different angles, two with a hard shadow across the paper:

![Four phone photos, the detected page corners, and the finished scans](results/real_comparison_grid.jpg)

| Photo | Rectified | Scan | Mean corner error | Black border in scan |
|---|---|---|---|---|
| 01 steep angle, soft focus | [view](results/real_rectified_01.jpg) | [view](results/real_scan_01.jpg) | 10.5 → **4.6 px** | 44.8% → **1.1%** |
| 02 near overhead, shadow | [view](results/real_rectified_02.jpg) | [view](results/real_scan_02.jpg) | 10.1 → **3.2 px** | 40.8% → **0.2%** |
| 03 rotated, soft focus | [view](results/real_rectified_03.jpg) | [view](results/real_scan_03.jpg) | 10.4 → **4.6 px** | 53.8% → **0.0%** |
| 04 low angle, shadow | [view](results/real_rectified_04.jpg) | [view](results/real_scan_04.jpg) | 9.1 → **3.8 px** | 29.7% → **0.0%** |

Arrows show the original settings → the tuned ones in [`docscan/config.py`](docscan/config.py). Corner error is measured on 4000×3000 photos against corners read by eye (about ±2 px). Black border is the share of black pixels in the outermost 8 px of the scan. The settings were tuned on these same four photos, so treat the numbers as a demonstration, not a benchmark.

The tuning matters most where the focus is soft:

![Old and tuned settings compared on photos 01 and 03](results/real_tuning.jpg)

Scans use `--aspect a4`. Scans 02–04 were turned upright for display, because the pipeline does not detect text direction. Rebuild every figure with `python scripts/make_real_results.py`.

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

1. **Edges.** The image is downscaled to 1200 px tall, blurred, and run through Canny. Thresholds come from the image median, so one setting works across light and dark photos.
2. **Corners.** The largest contours are simplified with `approxPolyDP`; the first convex 4-gon covering ≥15% of the frame wins. Backups: an Otsu-threshold mask (white paper on a darker desk), then the Hough detector.
3. **Ordering.** Points are sorted TL/TR/BR/BL using the sum / difference trick.
4. **Homography.** Output width/height come from the longest opposite edges; `getPerspectiveTransform` + `warpPerspective` flatten the page. A 1.6% trim on each side removes the slivers of desk left by paper edges that are not perfectly straight.
5. **Clean-up.** Uneven lighting is removed by dividing the image by a morphologically estimated background, then a Gaussian adaptive threshold produces crisp black text on white. Its window scales with the page size, and tiny specks are removed afterwards.

## Installation

```bash
git clone https://github.com/Mergawy666/document-scanner.git
cd document-scanner
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional (searchable PDFs): `pip install -r requirements-ocr.txt` and install the [Tesseract](https://github.com/tesseract-ocr/tesseract) binary (plus the `ara` language pack for Arabic).

## Usage

```bash
# one photo -> flat scan
python -m docscan data/samples/synthetic_page.jpg -o output/page.png

# the real photos shown above
python -m docscan data/samples/real --aspect a4 -o output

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

## Tuning

Every parameter lives in [`docscan/config.py`](docscan/config.py).

| Symptom | Setting to change |
|---|---|
| Outline sits outside the paper | lower `EDGE_KERNEL`, raise `WORK_HEIGHT` |
| Page not found, outline has gaps | raise `EDGE_KERNEL`, lower `CANNY_LOW_FACTOR` / `CANNY_HIGH_FACTOR` |
| Page is small in the frame | lower `MIN_AREA_FRAC` |
| Dark slivers along the scan edge | raise `CROP_INSET` |
| Faint or blurry strokes break up | raise `ADAPTIVE_BLOCK_FRAC`, lower `ADAPTIVE_C` |
| Paper grain shows as dots | raise `ADAPTIVE_C` or `MIN_SPECK_FRAC` |

## Project structure

```
docscan/
├── config.py      # all tunable parameters
├── detect.py      # contour + Hough corner detection, manual selection
├── geometry.py    # point ordering, line intersection
├── warp.py        # four-point homography, aspect presets
├── enhance.py     # shadow removal, adaptive threshold
├── pipeline.py    # scan_image(): detect -> warp -> enhance
├── pdf.py         # multi-page / searchable PDF
├── cli.py         # command line interface
└── synthetic.py   # synthetic test photos with known ground truth
tests/             # pytest suite
scripts/make_demo.py          # synthetic figure, or one of your photos
scripts/make_real_results.py  # every real-photo figure
data/samples/      # small sample images (keep your own big sets out of git)
results/           # figures used in this README
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build synthetic photos with *known* corners and check that detection lands within a few pixels, that warping keeps the right orientation and aspect, that `bw` output is truly binary, and that a blank image falls back gracefully. The four real photos are regression tests too: corners must stay within 10 px and the scan edge must stay clean.

## Limitations

- **Unknown aspect ratio.** A homography alone cannot recover the real page proportions from one photo; the output size is estimated from edge lengths. Use `--aspect a4|id` for exact proportions.
- **Low contrast.** White paper on a white table has no edge to find — use `--method manual`.
- **Soft focus.** Very faint lines in a blurry part of the photo can still come out dashed, and blurry strokes come out thicker. Tap to focus on the text before shooting.
- **Text direction.** A page photographed sideways gives a sideways scan.
- **Trimmed edges.** The default trim can cut marks that touch the very edge of the paper; set `CROP_INSET = 0` to keep them.
- **Curved pages** (open books) are not flattened; that needs dewarping, a possible future extension.
- Pages that fill the whole frame fall back to the full image.

## Roadmap

- [ ] Evaluate on a 30–50 photo set and report corner-detection success rate
- [ ] Book-page dewarping
- [ ] Auto-rotate pages using text orientation
- [ ] Simple web / Streamlit front end

## License

MIT — see [LICENSE](LICENSE).
