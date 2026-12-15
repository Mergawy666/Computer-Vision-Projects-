# 🪙 Egyptian Coin Counter & Sorter

Take **one overhead photo** of scattered Egyptian coins and get the **count per denomination and the total value in EGP** — using only classical computer vision (OpenCV + NumPy, no machine learning).

## Results on real photos

Three phone photos (no flash, white paper) of the same seven Egyptian coins, issued between the Farouk era and today. **All 7 coins found and correctly valued in all 3 photos: 1.17 EGP each time.**

| Card reference, straight | Card reference, rotated | No card (manual scale) |
|---|---|---|
| ![](results/real_coins_card_01.jpg) | ![](results/real_coins_card_02.jpg) | ![](results/real_coins_nocard.jpg) |

Measured diameter in mm, next to the catalogue value:

| Coin | Catalogue | Card 01 | Card 02 | No card | What decides it |
|---|---|---|---|---|---|
| 2 piastres, Farouk (silver) | 19 | 18.6 | 19.4 | 19.1 | size + colour |
| 5 piastres 2004 | 18 | 17.9 | 18.7 | 18.3 | size + colour |
| 5 piastres 1972 | 25 | 24.7 | 25.8 | 25.2 | **design** |
| 10 piastres 1984 | 25 | 24.5 | 25.8 | 25.2 | **design** |
| 20 piastres 1984 | 27 | 26.8 | 28.2 | 27.4 | size |
| 25 piastres 1993 | 25 | 24.3 | 25.2 | 25.0 | **hole** |
| 50 piastres, Cleopatra | 23 | 22.8 | 23.7 | 23.3 | size + colour |

Average diameter error with the card: **0.3 mm** (card 01) and **0.7 mm** (card 02).

What each step adds (true total: 1.17 EGP):

| Configuration | Card 01 | Card 02 | No card |
|---|---|---|---|
| Current coins only (default table) | 4.50 | 3.75 | 3.75 |
| + older coins in the table | 0.92 | 0.92 | 0.92 |
| + hole check | 1.12 | 1.12 | 1.12 |
| + design check | **1.17** | **1.17** | **1.17** |

**How to read these numbers**
- This is one set of seven coins, not a benchmark. The settings were tuned on these same photos.
- The design references were cropped from the no-card photo, so the design check is only a fair test on the two card photos. The coins also show the same faces in every photo. A coin lying on its other side has no design reference: the 5 PT 1972 and 10 PT 1984 are then reported as `ambiguous`.
- The no-card photo has no independent scale. Its 5.8 px/mm comes from the holed 25 PT coin (25 mm across), so that coin's 25.0 mm is not a measurement. Any scale from 5.5 to 6.3 gives the same total.
- Card 02 measures about 3% large. The card lies in the corner of the frame and the camera was not perfectly level, so the scale at the card differs from the scale at the coins. Put the card right next to the coins.

Reproduce:

```bash
python -m coincounter data/samples/real_coins_card_01.jpg --coin-table data/coin_tables/egypt_extended.json -o results/real_coins_card_01.jpg
python -m coincounter data/samples/real_coins_card_02.jpg --coin-table data/coin_tables/egypt_extended.json -o results/real_coins_card_02.jpg
python -m coincounter data/samples/real_coins_nocard.jpg --coin-table data/coin_tables/egypt_extended.json --px-per-mm 5.8 -o results/real_coins_nocard.jpg
```

## How it works

![pipeline](results/pipeline_stages.jpg)

```
photo ─► find a reference object of KNOWN size (bank/ID card or A4 sheet) ─► pixels per mm
      ─► Gaussian blur ─► HoughCircles (radii limited to what a real coin can be at this scale)
      ─► sub-pixel rim refinement ─► diameter in mm
      ─► denomination: size bins  +  colour / ring check  +  hole and design checks (older coins)
      ─► value of every coin ─► total
```

1. **Calibration.** A coin's size in pixels means nothing until you know how many pixels make a millimetre. The scale is measured from a reference object in the same photo: an **ID-1 card** (85.60 × 53.98 mm, any bank card) or an **A4 sheet** (297 × 210 mm). Its outline is found robustly (illumination-flattened segmentation, several closing sizes, rectangle fit), then every side is snapped to the true edge with sub-pixel accuracy.
2. **Circles.** Gaussian blur, then `HoughCircles` — searching only radii a 21–25 mm coin can have at the measured scale, which removes most false circles.
3. **Sub-pixel radius.** Hough's radius is only good to a pixel or two, not enough to tell 21 mm from 23 mm. Each circle is refined by finding the rim along 96 rays and fitting a circle through the edge points (outliers rejected). A weak fit is retried on the outermost edge: on a bright silver coin on white paper the bead ring or portrait can be a stronger edge than the rim.
4. **Size bins.** The diameter in mm is compared with each denomination (Gaussian likelihood, σ = 0.7 mm). Anything further than 2 mm from every known size is reported as an **unknown object** and not counted — buttons, foreign coins and medals do not sneak into the total.
5. **Colour / ring check (stretch goal).** The three current coins are 21, 23 and 25 mm — only ~9% apart — so size alone is fragile. Their *look* is distinctive: **silver** (25 PT), **gold** (50 PT), **gold centre in a silver ring** (£1). Yellowness (Lab b\*) of the rim ring and of the centre is measured relative to the plain background, split with an adaptive threshold, and combined with the size likelihood.
6. **Hole and design checks (extended coin table).** The 5 PT 1972, 10 PT 1984 and 25 PT 1993 are all 25 mm copper-nickel, so size and colour cannot separate them. The 25 PT has a hole: its centre looks like paper. The other two are recognised by their relief: SIFT keypoints are matched with a reference photo of each design, and the matches must agree on one rotation. Between the three real photos the right design gets at least 25 agreeing matches and a wrong one at most 5, at any rotation (threshold: 12).
7. **Total.** Sum of the values of all recognised coins. Ambiguous or colour-decided coins are flagged in the output.

## The coin table

| Coin | Value | Diameter | Look |
|---|---|---|---|
| 25 piastres | 0.25 EGP | 21 mm | silver (nickel-plated steel) |
| 50 piastres | 0.50 EGP | 23 mm | gold (brass-plated steel), 2007– |
| 1 pound | 1.00 EGP | 25 mm | bimetal: gold centre, silver ring |
| 50 piastres (2005 issue) | 0.50 EGP | 25 mm | gold — **same size as the pound**, so only colour tells them apart |

**Older coins** are in `data/coin_tables/egypt_extended.json` (use it with `--coin-table`). It holds the four coins above plus:

| Coin | Value | Diameter | Look | Catalogue |
|---|---|---|---|---|
| 2 piastres, Farouk, 1937–1942 | 0.02 EGP | 19 mm | silver | KM 365 |
| 5 piastres 1972 (hawk) | 0.05 EGP | 25 mm | copper-nickel | KM A428 |
| 5 piastres 2004 | 0.05 EGP | 18 mm | brass | KM 941 |
| 10 piastres 1984 (Muhammad Ali Mosque) | 0.10 EGP | 25 mm | copper-nickel | KM 556 |
| 20 piastres 1984 | 0.20 EGP | 27 mm | copper-nickel | KM 557 |
| 25 piastres 1993 (holed) | 0.25 EGP | 25 mm | copper-nickel | KM 734 |

Values are face values. Several of these are demonetized, and the silver coin is worth more to a collector than its 2 piastres.

Specifications are from public numismatic catalogues (Numista, Wikipedia, Numismatic News) — **measure your own coins with a calliper** and edit `coincounter/coins.py` (or pass `--coin-table my.json`) if they differ. Egypt announced a new 2-pound coin and a revised 1-pound coin in April 2026; add them to a JSON table once you know their size and colour:

```json
[{"name": "25 piastres", "value": 0.25, "diameter_mm": 21.0, "look": "silver"},
 {"name": "2 pounds",    "value": 2.00, "diameter_mm": 27.0, "look": "bimetal"}]
```

Two optional keys: `"hole": true`, and `"design": "designs/my_coin.jpg"` (a square crop of one face, rim touching the sides, path relative to the JSON file).

## Results on synthetic photos (exact ground truth)

These come from the built-in photo generator (`coincounter/synthetic.py`), which draws the current coins at their real sizes with metallic looks, shadows, lighting and noise. They use the default coin table.

12 photos per scenario, 1600×1200 px, about 6 px/mm. "Total exactly right" counts photos where the computed total equals the true total to the piastre.

| Scenario | Total exactly right | Mean total error (EGP) | Coins found (recall / precision) | Denomination correct | Diameter error (mm) | Time |
|---|---|---|---|---|---|---|
| 6 coins, plain paper (card reference) | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 75 ms |
| 16 coins | 100% | 0.00 | 100% / 100% | 100% | 0.13 | 98 ms |
| 25 coins (crowded) | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 124 ms |
| touching coins | 92% | 0.06 | 100% / 100% | 99% | 0.18 | 90 ms |
| same-size confusables: £1 vs 2005 50 PT | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 88 ms |
| &nbsp;&nbsp;... same, **size only** (colour check off) | **0%** | **2.46** | 100% / 100% | **51%** | 0.12 | 56 ms |
| camera tilted 3° | 92% | 0.04 | 99% / 100% | 100% | 0.25 | 88 ms |
| camera tilted 8° | 100% | 0.00 | 100% / 100% | 100% | 0.66 | 93 ms |
| dark background | 100% | 0.00 | 100% / 100% | 100% | 0.22 | 217 ms |
| wood-grain background | 100% | 0.00 | 100% / 100% | 100% | 0.30 | 320 ms |
| dim + warm colour cast | 100% | 0.00 | 100% / 100% | 100% | 0.14 | 88 ms |
| heavy sensor noise | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 99 ms |
| 3 odd objects (button, medal) | 100% | 0.00 | 100% / 100% | 100% | 0.13 | 103 ms |
| A4 sheet as reference | 92% | 0.04 | 100% / 100% | 99% | 0.24 | 91 ms |
| manual scale (no reference object) | 100% | 0.00 | 100% / 100% | 100% | 0.12 | 79 ms |

**What the numbers say**
- Diameters are measured to about **0.12 mm** on clean photos — well inside the 2 mm gaps between denominations.
- **The colour check is the difference between 0% and 100%** when a £1 and an old 50 PT coin (both 25 mm) are mixed: size alone is a coin flip (51%).
- Photographing at an angle degrades the diameter measurement (0.66 mm at 8° — the scale differs across the frame); keep the camera as close to straight overhead as you can.
- Remaining errors come from touching coins, a slightly tilted camera, and a coin sitting right next to the paper's edge. They are reported as-is.

Reproduce with `python scripts/evaluate.py` (about 2 minutes).

### The colour check in action

![colour check](results/colour_check.jpg)

### More examples

| Card reference | A4 reference | Dark table, same-size coins |
|---|---|---|
| ![](results/annotated_sample_01_card.jpg) | ![](results/annotated_sample_02_a4.jpg) | ![](results/annotated_sample_03_dark_confusable.jpg) |

## Installation

```bash
git clone https://github.com/Mergawy666/coin-counter.git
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
4. Run the CLI and check the annotated image. If there are older coins in the photo, add `--coin-table data/coin_tables/egypt_extended.json`; with the default table they are mistaken for current ones.

## Project structure

```
coincounter/
├── coins.py       # denomination table + loader
├── config.py      # every tunable number
├── calibrate.py   # find the reference object, sub-pixel scale
├── detect.py      # blur, HoughCircles, sub-pixel radius refinement
├── classify.py    # size likelihood + colour / ring / hole checks
├── design.py      # design check (SIFT + RANSAC)
├── pipeline.py    # CoinCounter.count(): the whole pipeline
├── viz.py         # annotated image + summary strip
├── cli.py         # command line
└── synthetic.py   # photo generator with exact ground truth
data/coin_tables/  # extended table with older coins + design references
data/samples/      # 3 real photos, 3 synthetic ones
scripts/           # evaluate.py, make_demo.py
tests/             # 28 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Covered: coin table, reference detection (card and A4, error cases), sub-pixel radius refinement, crowded scenes, the size/colour scoring rules, exact totals on clean photos, colour check as the tie-breaker, dark / dim / tinted photos, manual scale, border cut-offs, photo down-scaling, output image, the CLI, and the three real photos (every coin, the total, the design check and its fallback).

## Limitations

- **Only three real photos of one coin set so far**, none with a £1 or a current 25 PT. The bimetal check has only seen synthetic coins.
- **Look-alikes missing from the extended table** are counted as their twin, for example the 20 PT 1992 (25 mm copper-nickel), the 10 PT 1992 (23 mm brass, like the 50 PT) and the 10 PT 2008 (19 mm, silver-coloured).
- **Perspective:** the reference and the coins must lie in one plane and the camera should look straight down; a tilt changes the scale across the frame.
- **Touching or overlapping coins** can merge into one Hough circle; keep them apart.
- **Coins very close to the paper or card edge** can be missed.
- **Foreign coins** within 2 mm of a known diameter are counted as the nearest Egyptian denomination (colour helps but cannot prove origin).
- **Worn or tarnished coins** change colour; the check is relative to the other coins in the photo, so a mix works better than a single coin.
- A coin cut by the image border is flagged and not counted.

## Roadmap

- [x] Real photos of older coins, with hole and design checks
- [ ] Real photos with the £1, the current 25 PT and the 2005 50 PT, and of both faces of every coin
- [ ] Ellipse fitting + perspective correction using the reference card
- [ ] Separate touching coins with a distance-transform / watershed step
- [ ] Support the new 2026 coins once their specifications are confirmed

## License

MIT — see [LICENSE](LICENSE).
