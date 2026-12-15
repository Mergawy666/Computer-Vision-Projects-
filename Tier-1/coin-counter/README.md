# 🪙 Egyptian Coin Counter & Sorter

Take **one overhead photo** of scattered Egyptian coins and get the **count per denomination and the total value in EGP** — using only classical computer vision (OpenCV + NumPy, no machine learning).

![pipeline](results/pipeline_stages.jpg)

> ⚠️ **About the data in this repo.** The sample photos and every number below come from a built-in *synthetic* photo generator (`coincounter/synthetic.py`) that draws coins at their real sizes with metallic looks, shadows, lighting and noise, and gives exact ground truth. **Photograph your own coins** (see [Using your own photos](#using-your-own-photos)) and add the result to this README before you present the project.

## How it works

```
photo ─► find a reference object of KNOWN size (bank/ID card or A4 sheet) ─► pixels per mm
      ─► Gaussian blur ─► HoughCircles (radii limited to what a real coin can be at this scale)
      ─► sub-pixel rim refinement ─► diameter in mm
      ─► denomination: size bins  +  colour / ring check (stretch goal)
      ─► value of every coin ─► total
```

1. **Calibration.** A coin's size in pixels means nothing until you know how many pixels make a millimetre. The scale is measured from a reference object in the same photo: an **ID-1 card** (85.60 × 53.98 mm, any bank card) or an **A4 sheet** (297 × 210 mm). Its outline is found robustly (illumination-flattened segmentation, several closing sizes, rectangle fit), then every side is snapped to the true edge with sub-pixel accuracy.
2. **Circles.** Gaussian blur, then `HoughCircles` — searching only radii a 21–25 mm coin can have at the measured scale, which removes most false circles.
3. **Sub-pixel radius.** Hough's radius is only good to a pixel or two, not enough to tell 21 mm from 23 mm. Each circle is refined by finding the rim along 96 rays and fitting a circle through the edge points (outliers rejected).
4. **Size bins.** The diameter in mm is compared with each denomination (Gaussian likelihood, σ = 0.7 mm). Anything further than 2 mm from every known size is reported as an **unknown object** and not counted — buttons, foreign coins and medals do not sneak into the total.
5. **Colour / ring check (stretch goal).** The three current coins are 21, 23 and 25 mm — only ~9% apart — so size alone is fragile. Their *look* is distinctive: **silver** (25 PT), **gold** (50 PT), **gold centre in a silver ring** (£1). Yellowness (Lab b\*) of the rim ring and of the centre is measured relative to the plain background, split with an adaptive threshold, and combined with the size likelihood.
6. **Total.** Sum of the values of all recognised coins. Ambiguous or colour-decided coins are flagged in the output.

## The coin table

| Coin | Value | Diameter | Look |
|---|---|---|---|
| 25 piastres | 0.25 EGP | 21 mm | silver (nickel-plated steel) |
| 50 piastres | 0.50 EGP | 23 mm | gold (brass-plated steel), 2007– |
| 1 pound | 1.00 EGP | 25 mm | bimetal: gold centre, silver ring |
| 50 piastres (2005 issue) | 0.50 EGP | 25 mm | gold — **same size as the pound**, so only colour tells them apart |

Specifications are from public numismatic catalogues (Numista, Wikipedia, Numismatic News) — **measure your own coins with a calliper** and edit `coincounter/coins.py` (or pass `--coin-table my.json`) if they differ. Egypt announced a new 2-pound coin and a revised 1-pound coin in April 2026; add them to a JSON table once you know their size and colour:

```json
[{"name": "25 piastres", "value": 0.25, "diameter_mm": 21.0, "look": "silver"},
 {"name": "2 pounds",    "value": 2.00, "diameter_mm": 27.0, "look": "bimetal"}]
```

## Results (synthetic photos with exact ground truth)

12 photos per scenario, 1600×1200 px, about 6 px/mm. "Total exactly right" counts photos where the computed total equals the true total to the piastre.

| Scenario | Total exactly right | Mean total error (EGP) | Coins found (recall / precision) | Denomination correct | Diameter error (mm) | Time |
|---|---|---|---|---|---|---|
| 6 coins, plain paper (card reference) | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 70 ms |
| 16 coins | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 98 ms |
| 25 coins (crowded) | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 114 ms |
| touching coins | 92% | 0.06 | 100% / 100% | 99% | 0.14 | 92 ms |
| same-size confusables: £1 vs 2005 50 PT | 100% | 0.00 | 100% / 100% | 100% | 0.11 | 84 ms |
| &nbsp;&nbsp;... same, **size only** (colour check off) | **0%** | **2.46** | 100% / 100% | **51%** | 0.11 | 52 ms |
| camera tilted 3° | 92% | 0.04 | 99% / 100% | 100% | 0.25 | 70 ms |
| camera tilted 8° | 100% | 0.00 | 100% / 100% | 100% | 0.63 | 65 ms |
| dark background | 100% | 0.00 | 100% / 100% | 100% | 0.22 | 189 ms |
| wood-grain background | 92% | 0.08 | 99% / 100% | 100% | 0.46 | 229 ms |
| dim + warm colour cast | 100% | 0.00 | 100% / 100% | 100% | 0.14 | 85 ms |
| heavy sensor noise | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 87 ms |
| 3 odd objects (button, medal) | 100% | 0.00 | 100% / 100% | 100% | 0.13 | 86 ms |
| A4 sheet as reference | 92% | 0.04 | 100% / 100% | 99% | 0.22 | 64 ms |
| manual scale (no reference object) | 100% | 0.00 | 100% / 100% | 100% | 0.11 | 81 ms |

**What the numbers say**
- Diameters are measured to about **0.12 mm** on clean photos — well inside the 2 mm gaps between denominations.
- **The colour check is the difference between 0% and 100%** when a £1 and an old 50 PT coin (both 25 mm) are mixed: size alone is a coin flip (51%).
- Photographing at an angle degrades the diameter measurement (0.63 mm at 8° — the scale differs across the frame); keep the camera as close to straight overhead as you can.
- Remaining errors come from touching coins, a streaky wood table, and a coin sitting right next to the paper's edge. They are reported as-is.

Reproduce with `python scripts/evaluate.py` (about 2 minutes).

### The colour check in action

![colour check](results/colour_check.jpg)

### More examples

| Card reference | A4 reference | Dark table, same-size coins |
|---|---|---|
| ![](results/annotated_sample_01_card.jpg) | ![](results/annotated_sample_02_a4.jpg) | ![](results/annotated_sample_03_dark_confusable.jpg) |

## Installation

```bash
git clone https://github.com/<your-username>/coin-counter.git
cd coin-counter
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# photo with a bank/ID card lying next to the coins
python -m coincounter data/samples/sample_01_card.jpg -o output/annotated.jpg --json output/result.json

# A4 sheet as the background / reference
python -m coincounter data/samples/sample_02_a4.jpg --ref a4

# no reference object: give the scale yourself (pixels per millimetre)
python -m coincounter photo.jpg --px-per-mm 6.0

# size-only classification (to see what the colour check adds)
python -m coincounter photo.jpg --no-color
```

Example output:

```
scale: 6.034 px/mm (from card)
   4 x 1 pound
   6 x 25 piastres
   6 x 50 piastres
   2 x unknown
TOTAL: 8.50 EGP  (16 coins, 2 unknown objects)
```

| Option | Meaning |
|---|---|
| `--ref card\|a4` | reference object of known size in the photo (default `card`) |
| `--px-per-mm N` | skip the reference and use this scale |
| `--no-color` | disable the colour / ring check |
| `--coin-table FILE` | use your own JSON list of coin types |
| `--param2 N` | HoughCircles sensitivity (lower finds more circles) |
| `--json FILE` | save every coin (position, diameter, denomination, confidence, flags) |

Python:

```python
import cv2
from coincounter import CoinCounter

res = CoinCounter().count(cv2.imread("photo.jpg"), reference="card")
print(res.total, res.counts)                  # 8.5  {'25 piastres': 6, '50 piastres': 6, '1 pound': 4, 'unknown': 2}
for c in res.coins:
    print(c.diameter_mm, c.kind.name if c.kind else "unknown", c.flags)
```

## Using your own photos

1. **Lay the coins flat** on a plain, matte background (white paper works well), well apart from each other, **at least ~1 cm from the edge of the paper and from the reference card**.
2. **Put a reference next to them**: a bank/ID card (fully visible, lying flat) or use an A4 sheet as the background. Keep it in the same plane as the coins.
3. **Shoot straight down** from 30–50 cm, with even light (avoid strong reflections on the metal), and keep every coin completely inside the frame.
4. Run the CLI, check the annotated image, and add it with the printed summary to `results/` and this README. Photograph a mix of all three denominations, and an old 50 piastres coin if you can find one.

## Project structure

```
coincounter/
├── coins.py       # denomination table + loader
├── config.py      # every tunable number
├── calibrate.py   # find the reference object, sub-pixel scale
├── detect.py      # blur, HoughCircles, sub-pixel radius refinement
├── classify.py    # size likelihood + colour / ring check
├── pipeline.py    # CoinCounter.count(): the whole pipeline
├── viz.py         # annotated image + summary strip
├── cli.py         # command line
└── synthetic.py   # photo generator with exact ground truth
scripts/           # evaluate.py, make_demo.py
tests/             # 23 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Covered: coin table, reference detection (card and A4, error cases), sub-pixel radius refinement, crowded scenes, the size/colour scoring rules, exact totals on clean photos, colour check as the tie-breaker, dark / dim / tinted photos, manual scale, border cut-offs, photo down-scaling, output image, and the CLI.

## Limitations

- **Validated on synthetic photos here.** Real coins add worn surfaces, glare, fingerprints and lens distortion; expect to tune `hough_param2` and the colour thresholds in `config.py`.
- **Perspective:** the reference and the coins must lie in one plane and the camera should look straight down; a tilt changes the scale across the frame.
- **Touching or overlapping coins** can merge into one Hough circle; keep them apart.
- **Coins very close to the paper or card edge** can be missed.
- **Foreign coins** within 2 mm of a known diameter are counted as the nearest Egyptian denomination (colour helps but cannot prove origin).
- **Worn or tarnished coins** change colour; the check is relative to the other coins in the photo, so a mix works better than a single coin.
- A coin cut by the image border is flagged and not counted.

## Roadmap

- [ ] Add photos of real coins (all denominations, plus the 2005 50 PT) and report accuracy on them
- [ ] Ellipse fitting + perspective correction using the reference card
- [ ] Separate touching coins with a distance-transform / watershed step
- [ ] Texture features (engraved numerals) as an extra check
- [ ] Support the new 2026 coins once their specifications are confirmed

## License

MIT — see [LICENSE](LICENSE).
