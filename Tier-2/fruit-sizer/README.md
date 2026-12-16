# 🍅 Fruit & Produce Sizer

Put a **bank card next to your fruit, take one photo**, and get the **length and width of every item in cm** plus a **ripeness grade**. Classical computer vision only (OpenCV + NumPy), no machine learning.

![Original, mask, result](results/grid_sample_01_tomato_orange.jpg)

Project #8, *Photogrammetric Fruit & Produce Sizer*, for CSE381 / CSE5635 Computer Vision. It reuses the repository structure and the card detection of my [coin-counter](https://github.com/Mergawy666/coin-counter).

## Results at a glance

On synthetic photos with exact ground truth (10 photos per scenario, full table in [results/evaluation.md](results/evaluation.md)):

| | |
|---|---|
| Mean size error, level camera | **1.1 – 1.9%** (about 1 mm on a 75 mm tomato) |
| Mean size error, camera tilted 15° | 2.3% |
| Items found / false items | all / none |
| Mean error with the card scale alone, as in a plain "px per mm" solution | 11% |

**These are synthetic photos.** Real fruit has not been measured yet, and real photos will be worse. The section [Your own photos](#your-own-photos) explains how to measure that.

The only real-photo check so far uses flat objects: the two brass coins in my coin-counter photos (18 mm and 23 mm in the catalogue) measure **19.3 and 22.4 mm** in one photo and **18.4 and 22.5 mm** in the other ([photo](results/real_card_check_01.jpg)). The five grey coins are not detected at all: grey on white looks like shadow (see [Limitations](#limitations)).

## Quick start

```bash
git clone https://github.com/Mergawy666/fruit-sizer.git
cd fruit-sizer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m fruitsizer data/samples/sample_01_tomato_orange.jpg -o output/annotated.jpg --json output/result.json
```

```
scale: 2.415 px/mm (from card)
camera: 50 cm above the table, tilted 0 degrees (focal length: exif)
  #1  7.7 x 7.5 cm  ripe
  #2  7.1 x 7.0 cm  half-ripe
  #3  8.8 x 8.5 cm  ripe
  #4  6.9 x 6.7 cm  half-ripe
  #5  7.3 x 7.2 cm  ripe
Saved output/annotated.jpg
```

## How it works

![Pipeline stages](results/pipeline_stages.jpg)

```
photo ─► find the bank card ─► 4 corners ─► homography (pixels → mm on the table) + camera position
      ─► colour distance to the background ─► Otsu ─► morphology (─► GrabCut, optional) ─► outlines
      ─► outline in mm ─► height correction ─► smallest rotated rectangle ─► length × width in cm
      ─► HSV colour classes ─► ripeness index ─► unripe / half-ripe / ripe / overripe
```

## The calibration math

### 1. From pixels to millimetres

Every bank or ID card has the same size (ISO/IEC 7810 ID-1): **85.60 × 53.98 mm**. The card is found by its shape, then each side is fitted as a straight line through sub-pixel edge points. The four lines intersect in the four corners $(u_i, v_i)$.

Table and photo are related by a **homography** $H$, a 3×3 matrix with 8 unknowns. Four corners with known positions give 8 equations, exactly enough:

$$
\lambda \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\qquad (X, Y) \in \{(0,0),\ (85.60,0),\ (85.60,53.98),\ (0,53.98)\}\ \text{mm}
$$

Unlike a single px/mm number, $H$ stays correct when the camera is tilted. The 5 cm grid in panel 2 above is drawn with it.

### 2. Why the card alone is not enough

$H$ is only valid **on the table**. The widest part of a tomato is several centimetres above it, closer to the camera, so it looks bigger. For a sphere of radius $r$ right below a camera at height $D$:

$$
\text{seen} = \frac{\text{true}}{\sqrt{1 - 2r/D}}
\qquad\Rightarrow\qquad
75\ \text{mm tomato},\ D = 400\ \text{mm}:\ \text{reads } 83.2\ \text{mm} \ (+11\%)
$$

![Height correction](results/height_correction.jpg)

The fix needs the camera height $D$, and the card provides that too. Phones store the 35 mm equivalent focal length $f_{35}$ in the EXIF data, so

$$
f_{px} = f_{35} \cdot \frac{\sqrt{w^2 + h^2}}{43.27\ \text{mm}}
$$

With $f_{px}$, `cv2.solvePnP` turns the four corners into the full camera position: height, tilt, and the point right below the camera. The item is then treated as an ellipsoid resting on the table, with its centre at height $c = \tfrac12 \cdot$ `height_ratio` $\cdot$ thickness. Write its outline as an ellipse matrix $S$; let $\varphi$ be the viewing angle and $e$ the direction from the camera to the item:

$$
S_{true} = \left(1 - \frac{2c}{D}\right) S_{seen} - (c \tan\varphi)^2\, e e^\top
$$

The first term undoes the enlargement, the second the stretch of items away from the photo centre. The linear map that turns $S_{seen}$ into $S_{true}$ is applied to the outline itself, so it also works for pears and bananas.

### 3. What each step is worth

Same synthetic photos, parts of the pipeline switched off:

| Pipeline | Mean error, level camera | Mean error, tilted 10° |
|---|---|---|
| one px/mm scale from the card | 11.0% | 13.1% |
| + homography | 9.6% | 12.3% |
| + height correction, focal length assumed (26 mm) | **1.7%** | **1.9%** |
| + focal length from EXIF (default) | 1.7% | 1.9% |
| default + GrabCut | 1.8% | 1.9% |

- The **height correction** matters most by far.
- Assuming 26 mm when the camera really has 24 mm costs nothing measurable. A 2× zoom or ultra-wide lens would, so EXIF is still preferred.
- **GrabCut** is slower and not better here, so plain Otsu is the default. Try `--method grabcut` on photos with blurry or low-contrast outlines.

## Segmentation

Otsu on the grey image loses a lemon on white paper and counts every shadow as fruit. Instead, Otsu is applied to **how far each pixel's colour is from the background** (Lab distance):

1. The background colour is fitted as a smooth surface, so uneven light does not matter.
2. A shadow keeps the hue and only darkens it, so every pixel is compared with the background darkened by the best-fitting amount (down to 40%).
3. Otsu's threshold is limited to a sensible range (8 to 16), so one very vivid fruit cannot hide a pale one.
4. Closing fills glare, opening removes stems. Kernel sizes are in **millimetres**, so photo resolution does not matter.

## Ripeness grading (HSV)

The rim of each item is skipped, the colour cast is removed using the background if that is neutral (paper, not wood), and every remaining pixel is put in a class. OpenCV scale: H 0–179, S and V 0–255.

| Class | Hue | Also needs |
|---|---|---|
| red | H < 9 or H ≥ 170 | S ≥ 60 |
| orange | 9 – 20 | S ≥ 60 |
| yellow | 21 – 32 | S ≥ 60 |
| green | 33 – 89 | S ≥ 60 |
| dark / brown | any | V below 42% of the item's own bright parts, or below 40 |

Pixels in no class (glare, grey) are ignored. The **ripeness index** is the average ripeness of the coloured pixels, and what counts as ripe depends on the produce:

| `--produce` | green | yellow | orange | red | Use for |
|---|---|---|---|---|---|
| `default` | 0 | 0.5 | 1 | 1 | tomato, orange, mango, pepper |
| `yellow` | 0 | 1 | 1 | 1 | banana, lemon |
| `none` | – | – | – | – | cucumber, lime, green apple: size only |

| Grade | Rule |
|---|---|
| overripe | dark pixels ≥ 20% |
| unripe | index < 0.20 |
| half-ripe | 0.20 – 0.85 |
| ripe | index > 0.85 |

## Your own photos

1. **Lay the fruit and a bank card on a plain, matte surface**, not touching each other. White paper suits colourful fruit; use dark cloth for pale items (garlic, mushrooms). Cover the card number, or use an expired or membership card.
2. **Shoot straight down from 40–60 cm** with the normal 1× lens, in even light without flash. Keep everything inside the frame and the fruit near the middle.
3. **Copy the original file** (USB, Google Drive, or "send as document"). WhatsApp and similar apps remove the EXIF data. Convert HEIC (iPhone) to JPEG first.
4. Put the photos in `data/private/` (ignored by git) and run:

```bash
python -m fruitsizer data/private/my_tomatoes.jpg -o output/my_tomatoes.jpg
python -m fruitsizer data/private/my_bananas.jpg  --produce yellow
python scripts/make_demo.py --photos data/private/*.jpg          # original / mask / result grids in results/
```

5. **Check the annotated image first.** The purple outline must lie exactly on the card and the coloured outlines on the fruit. If not, see [Tuning](#tuning-configpy).
6. **Measure the error.** Measure the same fruit with a ruler or calliper, copy `data/measurements_template.csv` to `data/private/measurements.csv`, fill it in using the item numbers (#1, #2, ...) on the annotated photo, and run:

```bash
python scripts/evaluate_real.py data/private/measurements.csv    # writes results/real_photos.md
```

No EXIF data? Measure the distance from phone to table and pass it: `--camera-height 45` (in cm).

| Option | Meaning |
|---|---|
| `--produce default\|yellow\|none` | which colours count as ripe |
| `--ref card\|a4` | reference object (an A4 sheet under the fruit also works) |
| `--px-per-mm N` | no reference, give the scale directly |
| `--camera-height CM`, `--focal-35mm MM` | replace the EXIF focal length |
| `--height-ratio R` | height / width of the produce (default 0.9; flat things 0.1) |
| `--no-height-correction` | sizes on the table plane only |
| `--method otsu\|grabcut` | segmentation |
| `--grid FILE`, `--json FILE` | save the three-step grid / all numbers |

From Python:

```python
import cv2
from fruitsizer import FruitSizer
from fruitsizer.camera import focal_35mm_from_exif

path = "data/samples/sample_01_tomato_orange.jpg"
res = FruitSizer(profile="default").measure(cv2.imread(path), focal_35mm=focal_35mm_from_exif(path))
for item in res.measured:
    print(item.length_cm, item.width_cm, item.grade.label, item.flags)
```

## Tuning (`config.py`)

Every number lives in [`fruitsizer/config.py`](fruitsizer/config.py).

| Symptom | Change |
|---|---|
| Card not found | better contrast between card and table; smaller card in the photo: lower `card_min_area` |
| Shadow counted as fruit | raise `otsu_min`, or lower `shadow_min` for very dark shadows |
| Parts of a pale or brown fruit missing | lower `otsu_max`; use another background |
| Stem or leaves included in the length | raise `open_mm` (4 → 8) |
| Thin tips cut off (chili, bean) | lower `open_mm` (4 → 2) |
| Small fruit ignored (berries, cherries) | lower `min_size_mm` (15 → 8) |
| All sizes a few % too large or too small | check the focal length in the output; set `height_ratio` for your produce (flat tomato about 0.8, orange 1.0) |
| Orange fruit graded as yellow or red | move `orange_hue_max` / `red_hue_max` |
| "ripe" given too easily | raise `ripe_above` |
| Shaded side counted as brown | lower `dark_ratio`, or raise `overripe_dark` |

A new kind of produce is one line in `PROFILES`, for example `"strawberry": RipenessProfile(green=0.0, yellow=0.2, orange=0.6, red=1.0)`.

## Evaluation

The test photos are **ray-traced 3D scenes** ([`synthetic.py`](fruitsizer/synthetic.py)): solid fruit on a table, seen by a pinhole camera, with shadows, highlights, uneven light and noise. Flat discs would have hidden the 11% height error. The settings were chosen on photos with other random seeds than the ones evaluated.

```bash
python scripts/make_demo.py      # sample photos + all figures
python scripts/evaluate.py       # results/evaluation.md (a few minutes)
```

| Bananas and lemon (`--produce yellow`) | Dark background |
|---|---|
| ![](results/grid_sample_02_banana_lemon.jpg) | ![](results/grid_sample_04_dark.jpg) |

What these numbers do **not** show: the synthetic fruits are ellipsoids and swept shapes, close to what the height correction assumes, and the colours were designed together with the HSV thresholds. Lens distortion and unusual fruit shapes are not simulated.

## Project structure

```
fruitsizer/
├── config.py      # every tunable number + ripeness profiles
├── calibrate.py   # card → homography → camera position
├── camera.py      # focal length from EXIF
├── segment.py     # colour distance, Otsu, morphology, GrabCut
├── measure.py     # back-projection, height correction, bounding box
├── grade.py       # HSV classes → ripeness grade
├── pipeline.py    # FruitSizer.measure(): the whole pipeline
├── viz.py         # annotated image and grids
├── cli.py         # command line
└── synthetic.py   # 3D photo generator with exact ground truth
data/samples/      # 4 synthetic photos, 2 real ones (coins of known size)
scripts/           # make_demo.py, evaluate.py, evaluate_real.py
results/           # figures and evaluation.md
tests/             # pytest suite
```

### What changed from coin-counter

The card finder is the same. Three things had to change:
- **Corner order:** the old rule picked one corner twice for a card lying at 45°, which put the scale off by 20%. Corners are now sorted by angle.
- **Free side fit:** each side can now turn slightly, so the card may appear as a trapezoid. That is what makes the homography possible.
- **Second look:** if no rectangle matches within 10% of the card's proportions, a wider search covers strongly tilted cameras.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

36 tests: card at any rotation, homography, camera position, height correction against exact geometry, shadows, stems, HSV rules, white balance, full pipeline on six kinds of scene, cut-off items, the command line, the scripts and the two real photos.

## Limitations

- **No real fruit measured yet.** See [Your own photos](#your-own-photos).
- **The height is assumed, not measured:** `height_ratio` 0.9 fits round produce. Being wrong by 0.1 changes the size by about 1%.
- **Length and width are those of the bounding box.** For a curved banana, the width includes the curve.
- **Touching items** are measured as one, usually flagged as `concave outline`.
- **Grey items on white, brown on wood:** colours that look like a darker version of the background are taken for shadow. In the wooden-table figure above, this cuts a notch into the two-coloured mango, and its width reads 8.5 instead of 9.2 cm.
- **The card must lie flat on the same surface as the fruit.** A far-away card makes the result less certain; an A4 sheet under the fruit is more accurate (0.8% on synthetic photos).
- **Grades are colour only.** They say nothing about taste or firmness, and varieties that stay green need `--produce none`.

## License

MIT, see [LICENSE](LICENSE).
