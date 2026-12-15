# 🏛️ Panorama Stitcher — landmarks & campus, from scratch with classical CV

Stitch a series of overlapping photos of a landmark (or your campus) into one wide panorama — **any number of photos, in any order**. Built with OpenCV and NumPy only: SIFT/ORB features, ratio test, RANSAC homographies, inverse warping, exposure compensation and multi-band blending.

![build-up](results/buildup.gif)

![panorama](results/panorama.jpg)

> ⚠️ **About the data in this repo.** The photos in `data/samples/` and every number below come from a built-in *synthetic* photo generator (`stitcher/synthetic.py`): a procedurally painted desert-landmark scene photographed by a virtual hand-held camera (rotation jitter, exposure changes, vignetting, noise). It gives **exact ground truth**, which is what makes the accuracy figures measurable. **Run it on your own photo series** (see [Using your own photos](#using-your-own-photos)) and add that panorama to this README — a real landmark is what makes the repo shine.

## What it does

- **Automatic ordering:** give it the photos in any order; it finds which overlap, builds an image graph and recovers the left-to-right order.
- **N images, not just two:** a spanning tree of the strongest overlaps is aligned around a central reference photo to keep error low.
- **Rejects strangers:** a photo that does not overlap the series is detected and left out (with a warning).
- **Planar *or* cylindrical output:** a flat panorama explodes beyond ~90° field of view, so the stitcher estimates the focal length from the homographies and switches to a cylinder automatically.
- **Seamless blending:** exposure (gain) compensation + Burt–Adelson multi-band blending (feather and no-blend modes included for comparison).
- **Clean crop:** largest all-valid rectangle, no black borders.
- **From-scratch RANSAC:** `--ransac numpy` uses a hand-written normalised DLT + RANSAC instead of OpenCV's.

## Pipeline

```
photos ─► resize ─► SIFT (or ORB) keypoints + descriptors
       ─► match every pair (kNN + Lowe ratio test)
       ─► RANSAC homography per pair ─► keep pairs with enough inliers
       ─► image graph ─► largest component ─► maximum spanning tree ─► centre photo as reference
       ─► focal length (K⁻¹HK must be a rotation) ─► rotation of every camera
       ─► planar or cylindrical canvas  ─► INVERSE warping of every photo
       ─► gain compensation ─► multi-band blending ─► crop
```

| Stage | What happens | Code |
|---|---|---|
| Features | SIFT (default) or ORB, up to 4000 keypoints per photo | `features.py` |
| Matching | k=2 nearest neighbours, keep a match only if best < 0.75 × second best | `features.py` |
| Homography | normalised DLT inside RANSAC (4-point samples, adaptive iteration count, inlier refit) | `homography.py` |
| Pair test | accept if inliers ≥ 12 **and** inliers > 8 + 0.3 × matches (Brown & Lowe) — rejects chance alignments | `graph.py` |
| Graph | connected components, Kruskal maximum spanning tree on inlier counts, tree centre as reference | `graph.py` |
| Camera | the focal length is the one for which every `K⁻¹ H K` is closest to a rotation; rotations are chained along the tree | `camera.py` |
| Warping | for **every output pixel** compute where it comes from in the photo (inverse map) and sample bilinearly | `camera.py`, `warp.py` |
| Exposure | per-photo, per-channel gains from overlap means (least squares) | `blend.py` |
| Blending | each pixel belongs to the photo it is most central in; Laplacian bands are cross-faded over widths that grow with the band's wavelength | `blend.py` |

### Image graph — the automatic-ordering stretch goal

The files below were named `IMG_01…IMG_06` in *random* order. The graph shows the order recovered from the images alone (numbers = RANSAC inliers on each link; thick green links are the ones used for alignment):

![graph](results/graph.jpg)

### Matches and seams

| Inlier matches (green) vs rejected by RANSAC (red) | Which photo supplies each region |
|---|---|
| ![matches](results/matches.jpg) | ![seams](results/seams.jpg) |

### Why blending matters

![blending](results/blend_comparison.jpg)

Top: plain paste, no exposure fix — brightness steps and hard seams. Middle: feather. Bottom: gain compensation + multi-band.

## Results (synthetic series with exact ground truth)

Photos are 960×720. "Corner error" = how far the four corners (and centre) of a photo land from where the *true* camera rotation puts them, measured for each pair of neighbouring photos after the whole chain of alignments.

| Scenario | Order recovered | Projection | Focal error | Corner error mean / max (px) | Weakest link (inliers) | Time |
|---|---|---|---|---|---|---|
| 3 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.42 / 0.44 | 715 | 1.8s |
| 3 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.95 / 1.19 | 518 | 1.7s |
| 4 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.33 / 0.43 | 752 | 2.7s |
| 4 photos, 40% overlap (scene 1) | yes | cylindrical | 0.1% | 0.71 / 1.10 | 560 | 2.7s |
| 5 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.59 / 0.76 | 667 | 4.3s |
| 5 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.27 / 0.65 | 538 | 4.5s |
| 6 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.50 / 1.14 | 630 | 5.8s |
| 6 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.70 / 0.93 | 526 | 5.8s |
| 8 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.74 / 1.71 | 592 | 10.3s |
| 8 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.60 / 1.52 | 454 | 10.3s |
| 3 photos, narrow FOV (planar) | yes | planar | 0.1% | 0.18 / 0.21 | 572 | 1.4s |
| 5 photos, 20% overlap | yes | cylindrical | 0.3% | 11.87 / 32.82 | 121 | 4.6s |
| 5 photos, 30% overlap | yes | cylindrical | 0.0% | 2.75 / 7.83 | 286 | 4.6s |
| 5 photos, 55% overlap | yes | cylindrical | 0.1% | 0.27 / 0.37 | 969 | 4.1s |
| 5 photos, ORB detector | yes | cylindrical | 0.1% | 8.92 / 12.86 | 251 | 2.0s |
| 5 photos, from-scratch RANSAC | yes | cylindrical | 0.0% | 0.61 / 0.78 | 667 | 7.2s |
| 5 photos + 1 unrelated photo | yes (+ outlier rejected) | cylindrical | 0.0% | 0.59 / 0.76 | 667 | 5.7s |

**Reading the table**
- All 17 runs recovered the correct order; mean corner error is 1.8 px.
- At the recommended **~40% overlap** the error is below ~1 px, up to 8 photos.
- **Overlap is the knob that matters:** 30% still works (≈3 px), 20% degrades to ≈12 px with only ~120 inliers on the weakest link. Take photos with at least 30–40% overlap.
- **SIFT vs ORB:** ORB is about 2× faster but ~15× less accurate here (8.9 px vs 0.6 px) — SIFT is the default for a reason.
- The from-scratch RANSAC matches OpenCV's accuracy (0.61 vs 0.59 px).

Reproduce with `python scripts/evaluate.py` (≈2 min).

## Installation

```bash
git clone https://github.com/<your-username>/panorama-stitcher.git
cd panorama-stitcher
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Needs OpenCV ≥ 4.4 (SIFT is in the main package).

## Usage

```bash
# the bundled sample photos (deliberately in shuffled order)
python -m stitcher data/samples -o output/panorama.jpg --debug output/debug

# your own photos: a folder and/or individual files, any order
python -m stitcher my_photos/ -o output/campus.jpg
python -m stitcher a.jpg b.jpg c.jpg d.jpg -o output/pano.jpg
```

| Option | Meaning |
|---|---|
| `--projection auto\|planar\|cylindrical` | auto picks a cylinder when the total field of view exceeds 100° |
| `--blend multiband\|feather\|none` | compositing method |
| `--detector sift\|orb` | feature type (ORB is faster, less accurate) |
| `--ransac opencv\|numpy` | OpenCV's RANSAC or the from-scratch one |
| `--crop inner\|bbox\|none` | remove black borders / keep the full canvas |
| `--no-gain` | turn off exposure compensation |
| `--max-dim N` | resize photos so the longest side is N px (default 1280) |
| `--debug DIR` | save match images, the image graph and the seam map |

Python:

```python
import cv2
from stitcher import Config, Stitcher

images = [cv2.imread(p) for p in ["a.jpg", "b.jpg", "c.jpg"]]
res = Stitcher(Config(blend="multiband")).stitch(images)
cv2.imwrite("pano.jpg", res.pano)
print(res.order, res.projection, res.focal)     # left-to-right order, "cylindrical", focal in px
```

## Using your own photos

1. **Shoot** from one spot, rotating on the spot (not walking sideways), holding the phone the same way every time, with **30–40% overlap**. Lock exposure and white balance if your camera allows it. 4–8 photos is a good first series.
2. **Run** `python -m stitcher your_photos/ -o output/panorama.jpg --debug output/debug` and open `debug/graph.jpg` to check the recovered order and links.
3. **Add** your panorama and the graph image to `results/` and this README. Do the campus and a landmark; a real wide shot is the most convincing demo.

## Project structure

```
stitcher/
├── config.py       # every tunable number
├── features.py     # SIFT / ORB, ratio-test matching
├── homography.py   # DLT, from-scratch RANSAC, OpenCV wrapper
├── graph.py        # pair matching, components, spanning tree, reference, chaining
├── camera.py       # focal length, rotations, planar + cylindrical projectors
├── warp.py         # inverse warping into canvas patches
├── blend.py        # gain compensation, feather, multi-band
├── crop.py         # largest inner rectangle
├── stitch.py       # Stitcher.stitch(): the whole pipeline
├── viz.py          # match / graph / seam images
├── cli.py          # command line
└── synthetic.py    # photo-series generator with exact ground truth
scripts/            # evaluate.py, make_demo.py
tests/              # 22 pytest tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Covered: DLT and RANSAC accuracy (with 40% outliers, against OpenCV), ratio test, pair-acceptance rule, graph / spanning tree / reference / homography chaining, focal-length recovery, projection round-trips, gain compensation, blenders (range, coverage, smoothness), crop geometry, and end-to-end runs (shuffled order, unrelated photo, planar vs cylindrical, ORB, numpy RANSAC, no-overlap error, CLI).

## Limitations

- **Pure rotation assumed.** If you walk while shooting, or the scene is close (parallax), expect ghosting; the tool warns when the rotation model fits poorly.
- **One camera, one zoom** for the whole series.
- **No lens-distortion correction and no bundle adjustment:** errors can slowly accumulate over very long series.
- **Moving objects** (people, cars) can ghost in overlaps.
- Validated on synthetic photos here; real photos will expose more (lighting changes, repetitive textures, lens distortion).

## Roadmap

- [ ] Add your own landmark and campus panoramas to the README
- [ ] Bundle adjustment of all rotations and the focal length
- [ ] Seam finding with graph cuts to avoid moving objects
- [ ] Spherical projection for full 360° panoramas
- [ ] Lens-distortion estimation

## License

MIT — see [LICENSE](LICENSE).
