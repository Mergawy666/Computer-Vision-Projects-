# Evaluation on synthetic photos

10 photos per scenario, 1600 x 1200 px, camera 50 cm above the table unless stated. Synthetic photos only: real photos will be worse.

## Scenarios

| Scenario | Items | Found (false) | Length error | Width error | Mean error | Bias | Grade correct |
|---|---|---|---|---|---|---|---|
| tomato / orange / mango on white paper | 40 | 100% (0) | 1.1 mm | 1.0 mm | 1.3% | -0.1% | 100% |
| banana / lemon / pear on white paper | 40 | 100% (0) | 1.2 mm | 0.9 mm | 1.4% | +0.6% | 100% |
| including overripe (brown patches) | 40 | 100% (0) | 1.0 mm | 1.0 mm | 1.3% | -0.2% | 100% |
| cucumbers (size only) | 30 | 100% (0) | 2.0 mm | 0.8 mm | 1.7% | +0.6% | - |
| dark background | 40 | 100% (0) | 1.0 mm | 1.1 mm | 1.3% | +0.3% | 100% |
| including overripe, dark background | 40 | 100% (0) | 1.2 mm | 1.0 mm | 1.4% | +0.2% | 100% |
| wooden table | 40 | 100% (0) | 1.0 mm | 1.0 mm | 1.3% | -0.2% | 100% |
| camera tilted 5 degrees | 40 | 100% (0) | 1.0 mm | 1.2 mm | 1.5% | -0.0% | 100% |
| camera tilted 15 degrees | 40 | 100% (0) | 1.4 mm | 2.2 mm | 2.3% | -0.5% | 95% |
| close up: camera at 35 cm, 2 items | 20 | 100% (0) | 0.8 mm | 0.8 mm | 1.1% | +0.0% | 100% |
| dim light + warm colour cast | 40 | 100% (0) | 1.5 mm | 1.5 mm | 1.9% | -1.1% | 98% |
| heavy sensor noise | 40 | 100% (0) | 1.3 mm | 1.2 mm | 1.6% | -0.2% | 100% |
| A4 sheet as reference | 21 | 100% (0) | 0.6 mm | 0.6 mm | 0.8% | +0.6% | 100% |
| no reference, scale given by hand | 40 | 100% (0) | 0.8 mm | 0.8 mm | 1.0% | +0.2% | 100% |

Errors are mean absolute errors. Bias is the mean signed error: positive = measured too large.

## What each step adds

The same photos, with parts of the pipeline switched off (24 mm camera).

| Pipeline | Level: mean error | bias | Tilted 10 degrees: mean error | bias |
|---|---|---|---|---|
| one px/mm scale from the card | 11.0% | +11.0% | 13.1% | +11.5% |
| + homography | 9.6% | +9.6% | 12.3% | +12.3% |
| + height correction, focal length assumed (26 mm) | 1.7% | +0.1% | 1.9% | +0.5% |
| + focal length from EXIF (**default**) | 1.7% | -0.9% | 1.9% | -0.6% |
| default, outline refined by GrabCut | 1.8% | -1.1% | 1.9% | -0.8% |

## Ripeness grades (all scenarios together)

| true \ graded | unripe | half-ripe | ripe | overripe | n/a |
|---|---|---|---|---|---|
| **unripe** | 195 | 0 | 0 | 0 | 0 |
| **half-ripe** | 1 | 147 | 1 | 1 | 0 |
| **ripe** | 0 | 0 | 122 | 0 | 0 |
| **overripe** | 0 | 0 | 0 | 14 | 0 |

The synthetic colours and the thresholds were designed together, so this table checks the logic. It does not show accuracy on real fruit.
