# 🛣️ lanedet — Explainable Lane Detection & Lane-Departure Warning

A **classical computer-vision** lane detector for dashcam video — built for Cairo Ring-Road-style driving, but camera-agnostic. No neural network: every decision is a short geometric rule you can read, test and audit line by line, which is exactly what a regulator (or a skeptical reviewer) can't do with a black-box CNN.

![demo](results/demo.gif)

*Left: day, right: night. Green/red polygon = ego lane, yellow = fitted markings, bottom gauge = position in lane, inset = edge map with the Hough segments chosen for each side. The red banner is the lane-departure warning.*

> ⚠️ **About the data in this repo.** The clips, GIF and numbers below come from a built-in *synthetic* road simulator (`lanedet/synthetic.py`) that renders lanes in correct perspective and provides exact ground truth. That is what makes the accuracy numbers measurable here. **Run it on real Ring-Road footage before quoting real-world performance** — see [Using your own footage](#using-your-own-footage).

## Pipeline

```
frame ─► grayscale ─► (night: CLAHE) ─► Gaussian blur ─► Canny
      ─► trapezoid ROI mask ─► HoughLinesP
      ─► paint test (white top-hat) ─► slope-based left / right split
      ─► pick the ego-lane line ─► least-squares fit
      ─► temporal smoothing (EMA + hold + outlier gate)
      ─► offset from lane centre ─► departure warning
```

| # | Stage | Rule (all thresholds live in `lanedet/config.py`) |
|---|---|---|
| 1 | Pre-processing | Grayscale + 5×5 blur. If mean ROI brightness drops below 70 (with hysteresis) the **night mode** adds CLAHE contrast and lower Canny thresholds. |
| 2 | Edges | Canny (50/150 by day, 25/75 at night). |
| 3 | ROI | Trapezoid mask removes sky, bonnet and far scenery. |
| 4 | Hough | `HoughLinesP`; minimum length and gap scale with frame height. |
| 4b | Paint test | A lane marking is a **bright stripe**; a road edge or shadow is only a *step*. A white top-hat filter keeps segments that run along a stripe and drops the rest. |
| 5 | Left / right split | Left marking ⇒ slope **negative** and in the left part of the image; right ⇒ slope **positive**, right part. Near-horizontal/vertical segments are discarded. |
| 5b | Choose the line | Segments are grouped by where they cross the bottom row; weak groups are ignored and the group **nearest the image centre** wins (the ego lane is bounded by the innermost markings, not the guard-rail). |
| 5c | Fit | Length-weighted least squares `x = m·y + b`, one robust refit, extrapolated to the top and bottom ROI rows. |
| 6 | Temporal smoothing | EMA (α = 0.3) per lane; **held for 10 frames** when a dashed line disappears; a measurement that jumps too far is rejected as an outlier. |
| 7 | Departure warning | Offset = pixel distance from lane centre × (3.5 m ÷ lane width in pixels). Warns beyond ±0.5 m for 3 consecutive frames; clears below ±0.35 m (hysteresis). |

`python -m lanedet video.mp4 --explain results/audit.jpg` saves an image with the output of **every stage** for the first frame:

![pipeline stages](results/pipeline_stages_day.jpg)

## Results (synthetic clips with exact ground truth)

150 frames per scenario, 960×540. "Lane error" is the distance between the fitted line and the true lane marking at the bottom ROI row. "Warning agrees" compares the detector's warning flag with the same warning logic fed the *true* offsets.

| Scenario | Both lanes found per frame | Both lanes tracked | Lane error L / R (px @ 960 wide) | Offset error (m) | Warning agrees with oracle |
|---|---|---|---|---|---|
| day_clear | 99% | 100% | 3.5 / 3.9 | 0.023 | 94% |
| day_curve | 99% | 100% | 3.8 / 4.8 | 0.036 | 91% |
| day_shadows | 95% | 100% | 4.0 / 3.9 | 0.024 | 93% |
| day_clutter (shadows + lead car + guard-rail) | 93% | 100% | 3.8 / 4.0 | 0.023 | 93% |
| day_worn_paint (35% worn) | 87% | 100% | 3.5 / 5.5 | 0.030 | 91% |
| night_clear | 99% | 100% | 3.8 / 3.3 | 0.021 | 97% |
| night_glare (street lamps, wet-road reflections, lead car) | 63% | 100% | 3.4 / 10.4 | 0.047 | 79% |
| night_curve_worn | 97% | 100% | 3.3 / 8.9 | 0.028 | 97% |

**Day vs night:** mean offset error 0.027 m by day, 0.032 m at night. The hardest case is night with glare: only 63% of single frames contain a clean measurement of both lines, and temporal smoothing is what keeps tracking at 100%. Detection takes about 4 ms/frame by day and 8 ms at night on a laptop CPU (no GPU).

Reproduce with `python scripts/evaluate.py` (writes `results/robustness.md` / `.json`).

### Design iterations (why the rules look the way they do)

These came from failures found while measuring, which is why the project has numbers rather than just screenshots:

1. **Longest line wins** locked onto the road edge instead of the dashed lane line (right-lane error ≈ 140 px) → switched to *innermost strong line*.
2. Tracking then locked onto the edge whenever the dashes were out of view → tightened the **outlier gate** to 5% of the width.
3. At night the edge still passed → added the **paint test** (white top-hat), plus a *relative* contrast rule so it works at any light level.

## Installation

```bash
git clone https://github.com/<your-username>/lane-detector.git
cd lane-detector
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# try it on the bundled synthetic clips
python -m lanedet data/samples/synthetic_day.mp4   -o output/day.mp4   --csv output/day.csv --pip
python -m lanedet data/samples/synthetic_night.mp4 -o output/night.mp4 --pip

# one image
python -m lanedet photo.jpg -o output/photo_lanes.jpg

# set up a new camera: draw the ROI on the first frame, then adjust it
python -m lanedet my_clip.mp4 --roi-preview
python -m lanedet my_clip.mp4 --roi "0.05,0.95 0.42,0.62 0.58,0.62 0.95,0.95"

# audit image of every pipeline stage
python -m lanedet my_clip.mp4 --explain output/audit.jpg
```

| Option | Meaning |
|---|---|
| `-o FILE` | annotated video / image |
| `--csv FILE` | per-frame log: lanes found, offset (m), warning, day/night, brightness |
| `--pip` | edge map + chosen Hough segments in the corner |
| `--roi "BL TL TR BR"` | ROI trapezoid as `x,y` fractions of the frame |
| `--warn-m`, `--lane-width-m` | warning threshold and real lane width in metres |
| `--camera-offset-px` | if the camera is not on the car's centre line |
| `--show` | live preview window |

From Python:

```python
import cv2
from lanedet import LaneDetector

det = LaneDetector()                    # stateful: feed consecutive frames
res = det.process(cv2.imread("frame.jpg"))
print(res.left, res.right)              # [x_bottom, x_top] per lane, smoothed
print(res.offset_m, res.warning, res.night)
```

## Using your own footage

1. **Record** a clip with the dashcam fixed in place (home-made Ring-Road clips are ideal), or download a public one — search *"lane detection dataset"* on Kaggle (TuSimple-style datasets and the Udacity lane-finding test videos are common starting points).
2. **Set the ROI** with `--roi-preview` until the trapezoid covers the road and excludes the bonnet and sky.
3. **Run** it and read the CSV: the percentage of frames with both lanes found, and how often the warning fires.
4. **Tune** `lanedet/config.py` (`paint_contrast`, Canny thresholds, `night_brightness`) if lines are missed or false lines appear, and add a short real-footage table to this README.

## Project structure

```
lanedet/
├── config.py      # every tunable number
├── preprocess.py  # grayscale, CLAHE, blur, Canny
├── roi.py         # trapezoid mask
├── lines.py       # Hough, paint test, left/right split, line choice, fit
├── tracking.py    # EMA smoothing, hold, outlier gate
├── departure.py   # offset in metres + warning logic
├── pipeline.py    # LaneDetector.process(frame)
├── overlay.py     # lane polygon, HUD, gauge, picture-in-picture
├── explain.py     # stage-by-stage audit image
├── video.py       # video in / out, CSV log
├── cli.py         # command line
└── synthetic.py   # road simulator with exact ground truth
scripts/           # evaluate.py, make_demo.py
tests/             # 18 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Unit tests cover the ROI, slope rule, line fit, line choice, paint test, tracker and warning logic. End-to-end tests check lane error on day/night synthetic scenes, automatic night switching, warning on/off behaviour, and the video + CLI round trip.

## Limitations

- **Synthetic validation only** in this repo; real footage will expose cases the simulator does not (faded paint, tyre marks, double lines, rain).
- Assumes a **flat road and a fixed, forward-facing camera**; the pixel-to-metre conversion uses the lane width at the bottom ROI row, so offset accuracy depends on the real lane width (`--lane-width-m`) and on the camera being near the car's axis.
- Lines are straight within the ROI, so tight curves are approximated.
- Lane changes: the tracker deliberately resists sudden jumps, so it re-locks after about 10 frames.

## Roadmap

- [ ] Evaluate on 3–5 real Ring-Road clips (day and night) and add the table
- [ ] Curved-lane fit (quadratic) and bird's-eye view
- [ ] Lead-vehicle edge cue inside the ego lane
- [ ] Yellow/white colour mask as an optional extra cue

## License

MIT — see [LICENSE](LICENSE).
