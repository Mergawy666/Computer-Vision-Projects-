# 🪪 idrectifier — Pilgrim ID & Luggage-Tag Rectifier

Turn a phone photo of an ID card or luggage tag, taken at an angle in **harsh sun and deep shadow**, into a flat, evenly lit image that OCR can read. **Classical computer vision only** (OpenCV + NumPy, no deep learning, no GPU).

Builds on my Tier 1 project, [document-scanner](https://github.com/Mergawy666/document-scanner).

## Results

![Photo, rectified card, enhanced card, and OCR text before and after](results/comparison_grid.jpg)

Green words were read correctly, red ones were not. Average over **60 held-out synthetic photos** (not used for tuning, none skipped):

| Stage | Character accuracy | Word accuracy |
|---|---|---|
| Original photo | 20.4% | 15.5% |
| Rectified (**before**) | 46.8% | 45.3% |
| + white balance | 46.3% | 45.2% |
| + white balance + CLAHE | 51.0% | 45.4% |
| + white balance + **shading correction** | **97.8%** | **99.2%** |
| + white balance + shading correction + CLAHE (**after**, default) | 96.7% | 98.9% |

Words improved on 56 photos, stayed the same on 4 and got worse on none. Corners were found within 1% of the photo diagonal on 58 of 60. The full report is in [`results/evaluation.md`](results/evaluation.md).

**What this shows**

- **White balance + CLAHE is not enough for OCR in hard shadow.** It looks better to the eye, but Tesseract still loses the shaded text. Dividing out the light is what fixes it.
- **CLAHE after shading correction costs about 1 point.** It sharpens faint print for human readers, but also amplifies noise. For OCR only, set `CLAHE_CLIP_LIMIT = 0` to turn it off.
- **These photos are synthetic.** They share fonts, layouts and a light model, so expect lower numbers on real photos. The same script measures those: see [Your own photos](#your-own-photos).

![Every enhancement stage on four cards](results/stages_grid.jpg)

## How it works

```
photo ─► log-domain colour Canny ─► contours + Hough propose quads ─► best-supported quad
      ─► line fit on each side ─► order TL,TR,BR,BL ─► homography + warpPerspective
      ─► white balance ─► shading correction ─► CLAHE on L of LAB ─► Tesseract (optional)
```

### 1. Corner detection

A hard shadow border is a strong edge. It can cut the card outline in two, which broke the Tier 1 detector on 20 of 24 test photos. Three changes fix that:

- **Log domain.** A pixel is `I = R · L` (reflectance × light). Since `log I = log R + log L`, a card border has the same step height in sun and in shade, so one pair of Canny thresholds fits both. All three colour channels are checked, because a dark blue header on dark ground has almost no grey-level edge.
- **Propose, then score.** Contours and sets of four Hough lines only propose quads. The winner maximises `mean side support × weakest side support × √area`, where support is the share of a side that lies on edge pixels. Edge pixels vote only along their own gradient direction, otherwise Hough "finds" lines running across barcode bars.
- **Line fit.** A line is fitted to the edge pixels of each side and neighbouring lines are intersected. This gives sub-pixel corners, even on cards with rounded ones.

### 2. Homography

A flat card seen by a pinhole camera is related to its flat image by a 3×3 matrix with 8 degrees of freedom:

```
s · [u v 1]ᵀ = H · [x y 1]ᵀ
```

Each point pair gives two linear equations, so four corners determine `H` exactly. `warpPerspective` resamples the photo through it.

### 3. White balance

Diagonal (von Kries) model: one gain per channel, applied in **linear light** because a JPEG stores gamma-encoded values.

| Method | Assumption | Gain for channel c |
|---|---|---|
| `white-patch` (default) | the brightest surface is white | `max(P) / P_c`, where `P` is the 95th percentile |
| `gray-world` | the average colour is grey | `max(mean) / mean_c` |

White-Patch is the default because coloured headers break the Gray-World assumption. Burnt-out pixels are ignored, and the smallest gain is 1 so that pure white stays white. One global gain cannot fix warm sun and bluish shade at once; step 4 handles that. On evenly lit photos white balance cuts the colour cast from 6.8° to 3.6°, while on sun-and-shade photos it makes no real difference.

### 4. Shading correction

The step that matters most. It estimates the light `L` and computes `R = I / L`, per channel and in linear light:

1. A morphological closing removes thin dark print and leaves the local background.
2. Background whose colour differs strongly from the paper is ink, such as a header, and is masked out. Shade changes brightness a lot but colour only a little.
3. Masked areas take the light of the nearest paper, so headers keep their colour.

Run with `--no-flatten` to get plain white balance + CLAHE.

### 5. CLAHE in LAB

Contrast-limited adaptive histogram equalisation, tile by tile, on the lightness channel `L` only, so hues do not shift. The clip limit caps how far noise is amplified.

### 6. OCR

Tesseract reads the rectified card (before) and the enhanced card (after) with identical settings. Without Tesseract, everything else still runs and the OCR step is skipped with a message.

## Installation

```bash
git clone https://github.com/Mergawy666/pilgrim-id-rectifier.git
cd pilgrim-id-rectifier
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For OCR, also run `pip install -r requirements-ocr.txt` and install the [Tesseract](https://github.com/tesseract-ocr/tesseract) program (plus the `ara` language pack for Arabic). If it is not on PATH, set `TESSERACT_CMD` in `config.py`.

## Usage

```bash
# one photo, or a whole folder
python -m idrectifier data/samples/id_03_band.jpg -o output
python -m idrectifier data/samples -o output --ocr --debug

# ID-1 proportions, Arabic + English text, find the reading direction
python -m idrectifier card.jpg --aspect id --ocr --lang ara+eng --rotate auto

# click the corners yourself (needs a display)
python -m idrectifier hard_photo.jpg --method manual
```

| Option | Meaning |
|---|---|
| `--method auto\|contour\|hough\|manual` | corner detection (default `auto`) |
| `--aspect id\|badge\|passport\|<ratio>` | force output proportions |
| `--wb white-patch\|gray-world\|none` | white balance method |
| `--no-flatten` | white balance + CLAHE only |
| `--rotate 0\|90\|180\|270\|auto` | turn the result clockwise; `auto` uses OCR |
| `--ocr` / `--lang` | save the text as `.txt` |
| `--debug` | save edges, outline and every stage to `output/debug/` |

```python
import cv2
from idrectifier import rectify_image

result = rectify_image(cv2.imread("photo.jpg"), ocr=True)
cv2.imwrite("card.png", result.enhanced)
print(result.ocr_before.text, result.ocr_after.text)
```

## Your own photos

Put photos in `data/real/`. For accuracy numbers, add the true text next to each one (`tag1.jpg` + `tag1.txt`).

```bash
python scripts/make_demo.py data/real --rotate auto
python scripts/evaluate.py --data data/real --rotate auto
```

Write those `.txt` files: OCR confidence cannot replace them. On the sample photos it barely moves, because Tesseract is confident about the few words it does find in a half-shaded card.

Results go to `results/real/`. **Git ignores both folders**, because ID cards are personal data. Use dummy or masked cards, and publish a safe one with `git add -f`.

## Tuning for real photos

Every parameter lives in [`idrectifier/config.py`](idrectifier/config.py). Run with `--debug` first: the `edges` and `outline` images show whether detection or enhancement is the problem.

| Symptom | Setting to change |
|---|---|
| Card not found, gaps in the outline | lower `CANNY_LOW` / `CANNY_HIGH` |
| Ground texture fills the edge image | raise `BLUR_SIGMA`, then `CANNY_HIGH` |
| Border missing in deep shade | raise `LOG_STRENGTH` |
| Outline cuts off the header | lower `CANNY_LOW` / `CANNY_HIGH`, or use `--method manual` |
| Card is small in the frame | lower `MIN_AREA_FRAC` |
| Ground visible along the edges | raise `CROP_INSET` |
| Colours still tinted | try `--wb gray-world` |
| Shadow still visible, or bold print turns hollow | raise `SHADING_KERNEL_FRAC` (try 0.1) |
| Coloured areas are bleached | lower `SHADING_MAX_CHROMA` |
| Grainy result | lower `CLAHE_CLIP_LIMIT`, raise `SHADING_MIN_LIGHT` |
| OCR skips or reorders lines | try `OCR_PSM` 6 or 11 |

## Project structure

```
idrectifier/
├── config.py        # all tunable parameters
├── detect.py        # log-domain edges, quad proposals, scoring, line fit
├── geometry.py      # point ordering, line intersection
├── warp.py          # four-point homography, aspect presets
├── whitebalance.py  # Gray-World, White-Patch, linear light
├── contrast.py      # shading correction, CLAHE in LAB
├── ocr.py           # optional Tesseract wrapper
├── metrics.py       # character / word accuracy, colour cast, lighting ratio
├── pipeline.py      # rectify_image(): detect -> warp -> enhance -> OCR
├── viz.py           # comparison figures
├── cli.py           # command line interface
└── synthetic.py     # sun / shadow photo renderer with known ground truth
tests/                  # pytest suite
scripts/make_samples.py # renders data/samples/
scripts/make_demo.py    # comparison grids
scripts/evaluate.py     # OCR accuracy report
data/samples/           # synthetic photos, true text, true corners
data/real/              # your photos (git-ignored)
results/                # figures and report used in this README
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests check corner accuracy under every shadow type, that a known colour cast is undone, that shading correction evens out the light without bleaching the header, that OCR improves on the samples, and that everything still works without Tesseract.

## Limitations

- **Synthetic evidence.** All names, numbers and cards are invented and rendered. Gloss, creases, plastic sleeves and motion blur are not simulated.
- **Portrait photos lose contrast.** Shading correction treats a large grey area as shaded paper. Use `*_rectified.png` when the face matters.
- **Dark header on dark ground in shade** can have no visible border, so the header is cut off (2 of 60 photos).
- **Burnt-out highlights** contain no information and cannot be recovered.
- **OCR layout mode matters.** With `OCR_PSM = 6` the result is 87.4% of words instead of 98.9% (before: 49.1%).
- **Cards turned about 45°** are ambiguous for the corner ordering and may come out turned; use `--rotate`.
- **Straps** crossing the tag edge, and curved or folded tags, are not handled.
- **Arabic** text works through `--lang ara+eng` but has not been evaluated.

## Roadmap

- [ ] Evaluate on 30+ real outdoor photos
- [ ] Evaluate Arabic text
- [ ] Keep portrait photos out of shading correction

## License

MIT — see [LICENSE](LICENSE).
