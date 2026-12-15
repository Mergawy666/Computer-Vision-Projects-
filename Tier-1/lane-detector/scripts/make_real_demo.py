"""Create the real-footage results shown at the top of the README.

    python scripts/make_real_demo.py data/private/my_clip.mp4

Runs the clip twice (default config and the `real` preset) and writes
results/real_lane_grid.jpg and results/real_lane_output.mp4 (H.264 through
ffmpeg when it is installed, otherwise OpenCV's larger mp4v). It also prints how
far the tracked lines are from the paint, using a colour threshold as a
reference: that reference never touches Canny or Hough, so it is an independent
check, but it is not hand-labelled ground truth.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lanedet import Config, LaneDetector  # noqa: E402
from lanedet.config import REAL_DASHCAM  # noqa: E402
from lanedet.explain import _title  # noqa: E402
from lanedet.overlay import draw_lanes, draw_roi, render  # noqa: E402

CHECK_ROWS = np.arange(0.55, 0.96, 0.05)      # fractions of the height
HORIZON = 0.40                                # of THIS camera; bounds the search corridors below


def _runs(mask, x0, min_len=3):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return [(a + x0, b + x0) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def paint_reference(frame):
    """{row: (yellow run or None, white centre or None)} from colour alone."""
    h, w = frame.shape[:2]
    out = {}
    for fy in CHECK_ROWS:
        y, t = int(round(fy * h)), (fy - HORIZON) / (1 - HORIZON)
        band = frame[y - 2:y + 3]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV).astype(int).mean(0)
        x0, x1 = int((0.45 - 0.26 * t) * w), int((0.45 - 0.06 * t) * w)
        c = hsv[x0:x1]
        runs = _runs((c[:, 0] > 8) & (c[:, 0] < 28) & (c[:, 1] > 110) & (c[:, 2] > 100), x0)
        x0, x1 = int((0.45 + 0.20 * t) * w), int((0.45 + 0.42 * t) * w)
        g = band[:, x0:x1].min(2).mean(0)
        white = None
        if g.max() - np.median(g) > 45:
            runs_w = _runs(g > (g.max() + np.median(g)) / 2, x0, 1)
            white = next((a + b) / 2 for a, b in runs_w if a <= x0 + int(g.argmax()) < b)
        out[y] = (runs[0] if runs else None, white)        # leftmost run = the main yellow line
    return out


def paint_errors(refs, results):
    """Mean |tracked line - paint centre| per frame, in pixels, for left and right."""
    half = {y: np.median([r[y][0][1] - r[y][0][0] for r in refs if r[y][0]]) / 2 for y in refs[0]}
    errs = ([], [])
    for ref, r in zip(refs, results):
        for side, lane in enumerate((r["left"], r["right"])):
            if lane is None:
                continue
            e = []
            for y, (yel, white) in ref.items():
                target = (yel[0] + half[y] if yel else None) if side == 0 else white
                if target is not None:
                    u = (y - r["y_top"]) / (r["y_bottom"] - r["y_top"])
                    e.append(abs(lane[1] + u * (lane[0] - lane[1]) - target))
            if e:
                errs[side].append(np.mean(e))
    return errs


class ClipWriter:
    def __init__(self, path, fps, size, crf):
        self.proc = self.cv = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % size,
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        self.proc.stdin.write(img.tobytes()) if self.proc else self.cv.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise RuntimeError("ffmpeg failed")
        else:
            self.cv.release()


def hough_view(frame, res, cfg):
    """ROI-masked Canny edges with the Hough segments chosen for each side."""
    img = cv2.cvtColor(cv2.dilate(res.edges, np.ones((3, 3), np.uint8)), cv2.COLOR_GRAY2BGR)
    for segs, col in ((res.left_segments, (255, 150, 0)), (res.right_segments, (0, 120, 255))):
        for x1, y1, x2, y2 in segs.astype(int):
            cv2.line(img, (x1, y1), (x2, y2), col, 5, cv2.LINE_AA)
    return draw_roi(img, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--grid-frames", type=int, nargs="+", default=[45, 150, 215, 290])
    ap.add_argument("--width", type=int, default=1280, help="width of the output clip")
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    cfgs = {"default": Config(), "real": Config(**REAL_DASHCAM)}
    dets = {k: LaneDetector(c) for k, c in cfgs.items()}
    stats = {k: [] for k in cfgs}
    refs, rows, writer, i = [], [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = {k: d.process(frame) for k, d in dets.items()}
        for k, r in res.items():
            stats[k].append(dict(left=r.left, right=r.right, y_top=r.y_top, y_bottom=r.y_bottom,
                                 raw=r.left_raw is not None and r.right_raw is not None))
        refs.append(paint_reference(frame))
        if writer is None:
            size = (args.width // 2 * 2, int(args.width * frame.shape[0] / frame.shape[1]) // 2 * 2)
            writer = ClipWriter(out / "real_lane_output.mp4", fps, size, args.crf)
        writer.write(cv2.resize(render(frame, res["real"], i, pip=True), size, interpolation=cv2.INTER_AREA))
        if i in args.grid_frames:
            panels = [(f"input (frame {i})", frame),
                      ("ROI + Canny + HoughLinesP (tuned)", hough_view(frame, res["real"], cfgs["real"])),
                      ("before: default config", draw_lanes(frame, res["default"])),
                      ("after: real preset", draw_lanes(frame, res["real"]))]
            rows.append(np.hstack([_title(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA), t)
                                   for t, im in panels]))
        i += 1
    writer.close()
    if rows:
        cv2.imwrite(str(out / "real_lane_grid.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

    print(f"{i} frames, clip {(out / 'real_lane_output.mp4').stat().st_size / 1e6:.1f} MB")
    for k, st in stats.items():
        el, er = paint_errors(refs, st)
        both = np.mean([s["left"] is not None and s["right"] is not None for s in st])
        print(f"{k:8s} both found {100 * np.mean([s['raw'] for s in st]):.0f}%  both tracked {100 * both:.0f}%  "
              f"left err {np.mean(el):.1f}px (worst frame {np.max(el):.1f}, {len(el)} frames)  "
              f"right err {np.mean(er):.1f}px (worst frame {np.max(er):.1f}, {len(er)} frames)")


if __name__ == "__main__":
    main()
