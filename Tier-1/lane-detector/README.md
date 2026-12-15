# 🛣️ lanedet — Explainable Lane Detection & Lane-Departure Warning

A **classical computer-vision** lane detector for dashcam video — built for Cairo Ring-Road-style driving, but camera-agnostic. No neural network: every decision is a short geometric rule you can read, test and audit line by line, which is exactly what a regulator (or a skeptical reviewer) can't do with a black-box CNN.

## Real dashcam footage

[![real-footage results](results/real_lane_grid.jpg)](results/real_lane_output.mp4)

**[▶ Watch the annotated 10-second clip](results/real_lane_output.mp4)** (1280×720, H.264)

*Columns: input · ROI-masked Canny edges with the chosen Hough segments · default config · tuned `real` preset. Rows: solid + dashed yellow line, end of the solid line, dashes only, dashes only.*

A two-lane highway in daylight, 303 frames at 1920×1080, with a yellow centre line on the left and a white edge line on the right. Halfway through, the solid yellow line ends and only short dashes remain.

| | Both lines found per frame | Both lines tracked | Left (yellow) error | Right (white) error |
|---|---|---|---|---|
| Default config (tuned on synthetic clips) | 25% | 57% | 11.0 px * | 2.4 px |
| **`real` preset** | **96%** | **100%** | **3.7 px** (worst frame 17.7) | **2.4 px** (worst frame 7.8) |

Errors are mean distances at 1920 px width between the tracked line and the centre of the paint; for scale, the yellow line is about 40 px wide near the car. The paint position comes from a colour threshold that shares nothing with Canny or Hough. It is an independent check, not hand-labelled ground truth. \* Only over the 174 frames where the default config had a left line at all.

What changed, and why (`REAL_DASHCAM` in [`lanedet/config.py`](lanedet/config.py)):

| Parameter | Default | Real | Reason |
|---|---|---|---|
| ROI (BL, TL, TR, BR) | (.04,.95) (.40,.64) (.60,.64) (.96,.95) | (.19,.96) (.40,.50) (.53,.50) (.82,.96) | The horizon is at ~40% of the height, so start higher to see more dashes; narrower to exclude the oncoming lane's line and the shoulder |
| Canny low / high | 50 / 150 | 20 / 60 | **The change that mattered most.** Yellow on grey asphalt is a weak step in grayscale |
| Hough threshold | 25 | 30 | Offsets the extra edges from the lower Canny thresholds |
| Hough min length / max gap (× height) | 0.05 / 0.06 | 0.04 / 0.04 | Accepts a single distant dash |
| `paint_relative` | 0.5 | 0.25 | Yellow is much dimmer than white and was rejected next to it |
| `alpha` (EMA) | 0.30 | 0.20 | Steadier line while only dashes are visible |

```bash
python -m lanedet my_clip.mp4 --preset real -o output/my_clip_lanes.mp4 --pip
python scripts/make_real_demo.py my_clip.mp4      # rebuilds the grid, the clip and the numbers above
```

> This is **one** 10-second daylight clip, and the preset was tuned on that same clip, so the table shows how well it fits this camera and road, not how well it generalises. The offset in metres on the overlay assumes a 3.5 m lane and a centred camera; it was not calibrated for this car.

## Synthetic demo (day and night)

![demo](results/demo.gif)

*Left: day, right: night. Green/red polygon = ego lane, yellow = fitted markings, bottom gauge = position in lane, inset = edge map with the Hough segments chosen for each side. The red banner is the lane-departure warning.*

> ⚠️ **About the synthetic data.** The GIF above and the accuracy numbers in [Results](#results-synthetic-clips-with-exact-ground-truth) come from a built-in *synthetic* road simulator (`lanedet/synthetic.py`) that renders lanes in correct perspective and provides exact ground truth. They use the default config, not the `real` preset. **Run it on real Ring-Road footage before quoting real-world performance** — see [Using your own footage](#using-your-own-footage).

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
| 2 | Edges | Canny (50/150 by day, 25/75 at night; 20/60 by day in the `real` preset). |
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
git clone https://github.com/Mergawy666/lane-detector.git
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
| `--preset default\|real` | parameter set from `config.py`: synthetic clips or real dashcam footage |
| `--roi "BL TL TR BR"` | ROI trapezoid as `x,y` fractions of the frame (overrides the preset) |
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
2. **Set the ROI** with `--preset real --roi-preview`, then `--roi`, until the trapezoid covers the road and excludes the bonnet and sky.
3. **Run** it with `--preset real` and read the CSV: the percentage of frames with both lanes found, and how often the warning fires.
4. **Tune** `lanedet/config.py` (`paint_contrast`, Canny thresholds, `night_brightness`) if lines are missed or false lines appear. If the yellow line is the one that drops out, lower Canny first.

## Project structure

```
lanedet/
├── config.py      # every tunable number + the `real` preset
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
scripts/           # evaluate.py, make_demo.py, make_real_demo.py
tests/             # 19 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Unit tests cover the ROI, slope rule, line fit, line choice, paint test, tracker, warning logic and the `real` preset on dim yellow dashes. End-to-end tests check lane error on day/night synthetic scenes, automatic night switching, warning on/off behaviour, and the video + CLI round trip.

## Limitations

- **Real footage so far is one daylight clip** on a straight, dry, empty road. Traffic, curves, rain, worn paint and real night driving are untested; the `real` preset does not retune night mode.
- While only yellow dashes are visible the left line can lag the paint by up to ~18 px (of 1920), because it rests on one or two short dashes plus smoothing.
- Assumes a **flat road and a fixed, forward-facing camera**; the pixel-to-metre conversion uses the lane width at the bottom ROI row, so offset accuracy depends on the real lane width (`--lane-width-m`) and on the camera being near the car's axis.
- Lines are straight within the ROI, so tight curves are approximated.
- Lane changes: the tracker deliberately resists sudden jumps, so it re-locks after about 10 frames.

## Roadmap

- [x] Tune and check on a first real dashcam clip
- [ ] Evaluate on 3–5 real Ring-Road clips (day and night) and add the table
- [ ] Curved-lane fit (quadratic) and bird's-eye view
- [ ] Lead-vehicle edge cue inside the ego lane
- [ ] Yellow/white colour mask as an optional extra cue

## License

MIT — see [LICENSE](LICENSE).
