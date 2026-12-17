# 🪪 idrectifier — Pilgrim ID & Luggage-Tag Rectifier

Turn a phone photo of an ID card or luggage tag, taken at an angle in **harsh sun and deep shadow**, into a flat, evenly lit image that OCR can read. **Classical computer vision only** (OpenCV + NumPy, no deep learning, no GPU).

Builds on my Tier 1 project, [document-scanner](https://github.com/Mergawy666/document-scanner).

## Results on real luggage tags

![Two real airline tags: photo, rectified, enhanced, OCR before and after](results/real_comparison_grid.jpg)

| Photo | What makes it hard | Words before | Words after | Characters before | Characters after |
|---|---|---|---|---|---|
| Fukuoka tag | runs out of the frame, torn, watermark over the print | 46.2% | **53.8%** | 66.7% | **70.4%** |
| JFK tag | turned about 50°, bent, touches other bright objects | 83.3% | **100%** | 95.7% | **100%** |

Green words were read correctly, red ones were not. Read these numbers with care:

- **Two photos are a demonstration, not a benchmark.** The gain is one extra word per tag, and both photos were used while developing the fallback below, so they are not held-out data.
- **Both tags are fairly evenly lit**, so there is little shadow to remove. The large gains come in hard shadow, which the synthetic test below measures.
- **The remaining Fukuoka errors are about the font.** Tesseract misreads the slashed zeros and blocky V of the dot-matrix print, and the weight is cut by the frame.
- Only text in the main reading direction is scored. Sideways and upside-down print is left out.

Full readings are in [`results/real_evaluation.md`](results/real_evaluation.md), and every stage is shown in [`results/real_stages_grid.jpg`](results/real_stages_grid.jpg).

*Photo credits: Fukuoka tag © Alamy (image R0GHE2, watermarked preview); JFK tag from a third-party press photo. They belong to their owners, are not covered by this repository's MIT licence, and the originals are not included.*

## Results in harsh sun and shadow

![Photo, rectified card, enhanced card, and OCR text before and after](results/comparison_grid.jpg)

Average over **60 held-out synthetic photos** (not used for tuning, none skipped):

| Stage | Character accuracy | Word accuracy |
|---|---|---|
| Original photo | 22.6% | 16.4% |
| Rectified (**before**) | 47.2% | 45.2% |
| + white balance | 47.0% | 45.4% |
| + white balance + CLAHE | 52.9% | 47.7% |
| + white balance + **shading correction** | **97.2%** | **99.5%** |
| + white balance + shading correction + CLAHE (**after**, default) | 95.0% | 99.2% |

Words improved on 57 photos, stayed the same on 3 and got worse on none. Corners were found within 1% of the photo diagonal on 58 of 60. The full report is in [`results/evaluation.md`](results/evaluation.md).

**What this shows**

- **White balance + CLAHE is not enough for OCR in hard shadow.** It looks better to the eye, but Tesseract still loses the shaded text. Dividing out the light is what fixes it.
- **CLAHE after shading correction costs about 2 points of character accuracy.** It sharpens faint print for human readers, but also amplifies noise. For OCR only, set `CLAHE_CLIP_LIMIT = 0` to turn it off.
- **These photos are synthetic.** They share fonts, layouts and a light model, so expect lower numbers on real photos, as the two tags above show.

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

**Tags without a complete outline.** An airline tag often runs out of the frame or bends away, so no four-sided outline exists. If no quad is found, or the paper is clearly larger than the quad, `strip.py` takes over:

1. Bright regions are segmented at two brightness levels, with and without coloured paper. The shape that fits best wins, which separates a tag from a metal bench or a second tag.
2. A line is fitted to each long side, ignoring torn corners and points on the photo border.
3. The ends are cut square to the sides. That gives four corners for the same homography. Parts outside the photo are filled with plain paper colour, never with invented content.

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

Tesseract reads the rectified card (before) and the enhanced card (after) with identical settings. Each image is read twice, as normal grayscale and as its brightest colour channel (which makes coloured paper edges disappear), and the reading with the higher confidence × length is kept. The true text is never used for that choice. Without Tesseract, everything else still runs and the OCR step is skipped with a message.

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
| `--method auto\|contour\|hough\|strip\|manual` | corner detection; `auto` falls back to `strip` for cut-off tags |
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

Results go to `results/real/`. **Git ignores both folders**, because ID cards are personal data. Add `--publish` to both commands to write `results/real_*` instead, which git does commit. Only do that for photos you took yourself or may show publicly, with no personal details.

## Tuning for real photos

Every parameter lives in [`idrectifier/config.py`](idrectifier/config.py). Run with `--debug` first: the `edges` and `outline` images show whether detection or enhancement is the problem.

| Symptom | Setting to change |
|---|---|
| Card not found, gaps in the outline | lower `CANNY_LOW` / `CANNY_HIGH` |
| Ground texture fills the edge image | raise `BLUR_SIGMA`, then `CANNY_HIGH` |
| Border missing in deep shade | raise `LOG_STRENGTH` |
| Outline cuts off the header | lower `CANNY_LOW` / `CANNY_HIGH`, or use `--method manual` |
| Card is small in the frame | lower `MIN_AREA_FRAC` (or `STRIP_MIN_AREA` for a cut-off tag) |
| Only a printed box on the tag is cropped | use `--method strip`, or lower `STRIP_MIN_GAIN` |
| Cut-off tag not found | lower `STRIP_MIN_FILL` or `STRIP_MIN_LENGTH` |
| Background taken for a cut-off tag | raise `STRIP_MIN_FILL` or `STRIP_MIN_GAIN` |
| Ground visible along the edges | raise `CROP_INSET` |
| Colours still tinted | try `--wb gray-world` |
| Shadow still visible, or bold print turns hollow | raise `SHADING_KERNEL_FRAC` (try 0.1) |
| Coloured areas are bleached | lower `SHADING_MAX_CHROMA` |
| Grainy result | lower `CLAHE_CLIP_LIMIT`, raise `SHADING_MIN_LIGHT` |
| OCR skips or reorders lines | try `OCR_PSM` 6 or 11 |
| Very large or very small print is missed | change `OCR_LONG_SIDE` (try 800 to 1600) |

## Project structure

```
idrectifier/
├── config.py        # all tunable parameters
├── detect.py        # log-domain edges, quad proposals, scoring, line fit
├── strip.py         # fallback for tags cut off by the frame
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

The tests check corner accuracy under every shadow type, that a known colour cast is undone, that shading correction evens out the light without bleaching the header, that cut-off tags are found, that OCR improves on the samples, and that everything still works without Tesseract.

## Limitations

- **Mostly synthetic evidence.** Apart from the two real tags, all names, numbers and cards are invented and rendered. Gloss, creases, plastic sleeves and motion blur are not simulated.
- **Portrait photos lose contrast.** Shading correction treats a large grey area as shaded paper. Use `*_rectified.png` when the face matters.
- **Dark header on dark ground in shade** can have no visible border, so the header is cut off (2 of 60 photos).
- **Burnt-out highlights** contain no information and cannot be recovered.
- **OCR layout mode matters.** With `OCR_PSM = 6` the result is 88.6% of words instead of 99.2% (before: 49.0%).
- **Cards turned about 45°** are ambiguous for the corner ordering and may come out turned; use `--rotate`.
- **Bent tags** are not straightened: only the flat panel is cropped, so the barcode end of the JFK tag is left out.
- **Dark or coloured tags** that run out of the frame are not found; the fallback expects bright paper.
- **Straps** crossing the tag edge are not handled.
- **Arabic** text works through `--lang ara+eng` but has not been evaluated.

## Roadmap

- [ ] Evaluate on 30+ own photos taken in real sun and shadow
- [ ] Evaluate Arabic text
- [ ] Keep portrait photos out of shading correction

## License

MIT — see [LICENSE](LICENSE).
