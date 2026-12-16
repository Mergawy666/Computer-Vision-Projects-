# Medical Imaging Screening Classifier

[![tests](https://github.com/Mergawy666/medical-screening-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/Mergawy666/medical-screening-classifier/actions/workflows/tests.yml)

Flags chest X-rays that may show **pneumonia**, using a frozen ImageNet backbone with a new classification head. It
reports recall and precision together, picks its decision threshold without looking at the test set, and shows which
regions drove its hits and its mistakes.

Project #18, Computer Vision (CSE381 / CSE5635).

> **Not a medical device.** This is coursework trained on X-rays of children aged one to five from a single hospital.

## Results

<!-- RESULTS:START -->
| Test metric | Threshold 0.50 | Screening threshold 0.660 | 95% CI (screening) |
|---|---|---|---|
| Recall (sensitivity) | 0.985 | **0.967** | 0.947 to 0.984 |
| Specificity | 0.645 | **0.748** | 0.689 to 0.799 |
| Precision (PPV) | 0.822 | **0.865** | 0.826 to 0.898 |
| F1 | 0.896 | **0.913** | 0.889 to 0.933 |
| Accuracy | 0.857 | **0.885** | 0.857 to 0.909 |
| ROC-AUC | 0.957 | 0.957 | 0.941 to 0.973 |
| Average precision | 0.964 | 0.964 | 0.938 to 0.984 |
| Missed pneumonia (FN) | 6 | **13** |  |
| False alarms (FP) | 83 | **59** |  |

`resnet18`, 12 epochs, 2.1 min on Tesla T4. Intervals resample patients.

- The threshold was chosen on validation images to reach 95% recall. On the test set that target **held**: recall is 96.7%. Specificity went from 99.0% on validation to 74.8% on test.
- Moving from 0.50 to the screening threshold of 0.660 gives 7 more missed pneumonias and 24 fewer false alarms on the 624 test images.
- Classified correctly by file-name group: normal 74.8%, bacteria 95.5%, virus 98.6%.
- Mean Grad-CAM heat outside the central area: TP 51%, FP 56%, FN 41%, TN 37%. An even spread would be 51%.

Full report: [`results/evaluation.md`](results/evaluation.md)
<!-- RESULTS:END -->

![Confusion matrices at both thresholds](results/confusion_matrix.png)

![Grad-CAM and occlusion maps for hits and mistakes](results/gradcam_grid.png)

Training curves: [`results/training_curves.png`](results/training_curves.png). Every misclassified test image:
[`results/misclassified.csv`](results/misclassified.csv).

## How it works

| Step | Choice | Why |
|---|---|---|
| Split | Official test folder untouched; `train` + `val` pooled and re-split **by patient ID** | The official `val` folder has 16 images. One child can have several X-rays, which must not sit on both sides |
| Input | Greyscale, stretched to 224 x 224 | Padding would reveal the original aspect ratio, a clue that has nothing to do with lungs |
| Augmentation | Small rotation, shift, zoom, contrast; **no mirror flip** | Mirroring puts the heart on the wrong side |
| Backbone | ResNet18 (or MobileNetV2), ImageNet weights, frozen **including BatchNorm statistics** | `requires_grad=False` alone does not stop BatchNorm from drifting |
| Head | Dropout and one linear layer, class-weighted loss | Pneumonia outnumbers normal about 3 to 1 in training |
| Threshold | Highest one that reaches 95% recall on **validation** | Choosing it on the test set would flatter the result |
| Uncertainty | 95% intervals that resample patients | Images of one child are not independent |

## Recall versus precision

The two kinds of mistake do not cost the same:

- A **false negative** is a child with pneumonia who is sent home. Low **recall** means more of these.
- A **false positive** is a healthy child who gets a second look. Low **precision** means more of these. Each one costs
  less, but too many use up radiologists' time and teach staff to ignore the flag.

A screening tool is there to avoid misses, so this project fixes a recall target first (95% on validation) and then
takes the best precision that still meets it. That is why the results show two thresholds.

**Here the rule raised the threshold, from 0.50 to 0.660.** Validation recall at 0.50 was already 96.0%, so there was
room to give some up. On the test set that trade was **7 more missed pneumonias for 24 fewer false alarms**. Whether it
is a good trade is a clinical decision, not a statistical one: if a miss costs more than about 3.4 false alarms, 0.50 was the
better setting. A stricter target, such as `--target-recall 0.98`, would act on that. The threshold has not been
re-tuned after seeing these test results, because that would make them meaningless.

![Recall, precision and specificity at every threshold](results/threshold_tradeoff.png)

**Accuracy is not enough.** In the test folder 390 of 624 images (62.5%) show pneumonia, so flagging everyone scores 62.5%
accuracy and 100% recall, and is useless.

**Precision does not travel.** It depends on how common the disease is. With this model's test recall (96.7%) and
specificity (74.8%):

| Where it is used | Pneumonia prevalence | Share of flags that are right |
|---|---|---|
| This test folder | 62.5% | 86.5% |
| A clinic where 1 in 10 is ill | 10% | 29.9% |
| Wide screening where 1 in 20 is ill | 5% | 16.8% |

The last two rows are Bayes' rule, not measurements. At 5% prevalence about five of every six flags would be false alarms.

## Reading the heatmaps

Two methods, because each can mislead on its own:

- **Grad-CAM** weighs the last convolutional maps by their gradient. It is fast, so it runs on every test image. Its grid
  is only 7 x 7, so each cell covers about 32 pixels: it can point to an area of the chest, not outline a lesion.
- **Occlusion sensitivity** covers one patch at a time and measures how much evidence is lost. It is slower but tests
  the model directly. Where both agree, the explanation is more believable.

Both maps explain the **predicted** class:

| Case | What the bright area means | What to look for |
|---|---|---|
| True positive | Supported PNEUMONIA | Does it sit on a cloudy area of lung, or on a marker, a shoulder or the image edge? |
| False positive | Supported PNEUMONIA, wrongly | Heart shadow, poor breath-in, or text and tubes |
| False negative | Supported NORMAL, wrongly | Did clear lung outvote a small or faint patch? |

The cases in the figure are chosen by rule, not by eye: true positives nearest the median score, and the most confident
errors.

### What they show

**The model is often right without clearly looking at the lungs.** (These are a student's observations, not a
radiologist's reading.)

- **True positives:** in the first case both methods peak at the outer chest wall and spill over the edge of the body. In
  the second they disagree: Grad-CAM points to the lung on the left of the image, occlusion to the one on the right.
- **False positives:** in the first, heat covers almost the whole chest, with no single suspicious spot. In the second it
  peaks along the chest wall, and the occlusion heat also covers the "R" marker beside it.
- **False negatives:** the evidence for NORMAL came from the **neck, spine and heart, not from clear lungs**. The first
  case has visible patchy shadows in the lung on the left of the image, and they were outvoted.

Six pictures prove little, so the report also measures all 624 test images: the share of Grad-CAM heat in the outer 15%
frame, where there is little lung. Heat spread evenly would put 51% there.

| Outcome | Heat in the outer frame |
|---|---|
| True positives | 51.4% |
| False positives | 56.2% |
| False negatives | 41.3% |
| True negatives | 36.8% |

When the model says PNEUMONIA, its heat is **no more central than chance**. That fits a model leaning partly on shortcuts
such as exposure, body outline or markers. It does not prove it: pneumonia can reach the edge of the lungs, the 7 x 7 grid
blurs heat outwards, and there are no lung masks in this dataset to check against.

## Error modes

13 missed pneumonias and 59 false alarms among 624 test images.

1. **Specificity collapsed between validation and test, from 99.0% to 74.8%.** This is the main weakness. Validation
   images came from the same folder as the training images, so the near-perfect score mostly shows the model knows that
   folder. The normal test images appear to differ in some way that this project did not identify.
2. **Many false alarms are confident.** 24 of the 59 scored above 0.90. Raising the threshold to 0.90 to remove the other
   35 would raise missed pneumonias from 13 to 50, so this needs a better model, not another threshold.
3. **Some misses are confident too.** 4 of the 13 scored below 0.15. Lowering the threshold to 0.30 would still miss them.
4. **Bacterial cases were missed more often than viral ones:** 11 of 242 (4.5%) against 2 of 148 (1.4%). I expected the
   opposite, since viral pneumonia tends to look fainter. With so few misses the gap could be partly chance.
5. **Possible leakage.** 320 of the 390 pneumonia test images carry a patient ID that also appears in training or
   validation. The dataset does not say whether it is the same child. On the 304 images without a repeated ID, recall is
   95.7% (67 of 70) and ROC-AUC 0.950, against 96.7% and 0.957 overall, so it does not explain the result.

Limits that no metric here can reveal:

- **One hospital, ages one to five.** Nothing here says how it would do on adults or at another hospital.
- **Two answers only.** It cannot say "something else is wrong" or "this image is unusable".
- **Labels come from experts reading images**, so the model inherits their mistakes.
- **A frozen ImageNet backbone** learned from everyday photographs. Fine-tuning the last block may do better, and was left
  out to keep to the brief. Cropping to the lungs first would be the most direct test of the shortcut concern.
- **Scores are not calibrated.** `P = 0.9` ranks above `P = 0.8`, but does not mean a 90% chance of pneumonia.

## Reproduce it

### On Kaggle

1. Create a notebook and use **File > Import Notebook** with
   [`notebooks/train_and_eval_kaggle.ipynb`](notebooks/train_and_eval_kaggle.ipynb).
2. **Add Input**: attach `paultimothymooney/chest-xray-pneumonia`.
3. In **Settings**, choose accelerator **GPU T4 x2** (not P100) and turn **Internet** on.
4. **Run All**, then download `medical-screening-results.zip`.
5. Unzip it in the repository root and run `python -m medscreen update-readme`.

The notebook carries a copy of the package, so it needs nothing from this repository. `scripts/build_notebook.py`
generates it, and a test fails if the two drift apart.

### Locally

```bash
git clone https://github.com/Mergawy666/medical-screening-classifier.git
cd medical-screening-classifier
pip install -e ".[dev]"

pytest                                   # synthetic images, no download, no GPU
python -m medscreen run                  # full experiment; see data/README.md for the dataset
python -m medscreen run --arch mobilenet_v2 --target-recall 0.98
python -m medscreen predict xray.jpeg --explain heatmap.png
```

Dry run without the dataset (its scores mean nothing):

```bash
python -m medscreen synth --out data/synthetic
python -m medscreen run --data-dir data/synthetic --results-dir /tmp/dry-run --weights none --image-size 64 --epochs 2
```

## Repository layout

```
medscreen/
  config.py      every setting
  data.py        find the dataset, split by patient, load, augment
  model.py       frozen backbone + new head
  train.py       training loop
  metrics.py     recall, precision, threshold choice, bootstrap
  explain.py     Grad-CAM and occlusion
  plots.py       figures
  report.py      evaluation.md and the README table
  pipeline.py    the steps, in order
  synthetic.py   fake X-rays for tests
  cli.py         run, predict, synth, update-readme
notebooks/       self-contained Kaggle notebook (generated)
scripts/         notebook generator
tests/           pytest suite
results/         figures, report, predictions and the trained head
```

## Data and licence

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), from Kermany et
al., *Cell* 172(5), 2018, [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010), CC BY 4.0.
The code is under the [MIT licence](LICENSE).
