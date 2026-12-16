# Arabic OCR: classical character segmentation + CNN

[![tests](https://github.com/Mergawy666/arabic-ocr-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/Mergawy666/arabic-ocr-classifier/actions/workflows/tests.yml)

Finds the letters in an image of **separated** Arabic writing with classical OpenCV, groups every
dot with its letter, and classifies each letter into one of 28 classes with a small PyTorch CNN
trained on [AHCD](https://www.kaggle.com/datasets/mloey1/ahcd1).

Project #14, Computer Vision (CSE381 / CSE5635).

![Segmentation and prediction strip](results/segmentation_demo.png)

The strip contains one real mistake: letter 2 is a dal (د) read as reh (ر) with only 56% confidence.

## Results

| Measurement | Result |
|---|---:|
| Letter accuracy, official AHCD test split (3,360 letters) | **97.86%** |
| Letter accuracy, writers never seen in training (2 of 5 folds, 6,720 letters) | **96.83%** |
| Letters isolated with all their dots, normal spacing | 99.2% |
| Letters isolated with all their dots, overhanging letters | 98.5 to 99.2% |
| Character error rate, segmentation + CNN, on 300 composed lines | 3.8% |

For reference, the AHCD authors report 94.9% on the official split. The CNN has 552,764 parameters.
These numbers come from a 30-epoch CPU run (646 s); a GPU run of the notebook will differ slightly.
Per-letter scores are in [results/evaluation.md](results/evaluation.md).

The line results use lines **composed from AHCD test letters** with uneven light, blur and noise,
because AHCD contains no words. They are not measurements on photographs.

## Quick start

```bash
git clone https://github.com/Mergawy666/arabic-ocr-classifier.git
cd arabic-ocr-classifier
pip install -e .[dev]

pytest                                              # 43 tests, no dataset needed
python -m arabicocr predict samples/line_3.png      # uses the included checkpoint
python -m arabicocr segment my_photo.jpg            # segmentation only
```

`predict` prints the top three guesses per letter and saves an annotated figure. For your own photo,
write the letters separately, with a dark pen, and crop to the writing.

Train and evaluate again (the folder is searched for the CSV or PNG files):

```bash
python -m arabicocr train --data path/to/ahcd                  # CNN
python -m arabicocr train --data path/to/ahcd --arch resnet18  # needs a GPU; not benchmarked here
```

### Kaggle

1. Import [`notebooks/train_and_eval_kaggle.ipynb`](notebooks/train_and_eval_kaggle.ipynb) in Kaggle.
2. *Add Input*: "Arabic Handwritten Characters Dataset" (`mloey1/ahcd1`).
3. Choose the **GPU T4 x2** accelerator and *Run All*.
4. Download `arabic_ocr_outputs.zip` and copy its `results/` and `models/` into the repository.

The notebook is self-contained: it writes the package source to disk, so it needs no internet.
After changing the package, run `python scripts/build_notebook.py`; a test fails if they differ.

## Segmentation pipeline

| Step | OpenCV | Why |
|---|---|---|
| Grayscale | `cvtColor` | |
| Polarity | closing + Otsu, both ways | Dark-on-light or light-on-dark: the reading with less ink is right |
| Flatten light | `morphologyEx` (close), `divide` | A shadow would otherwise end up as ink in Otsu |
| Denoise, binarise | `GaussianBlur`, `threshold` (Otsu) | Skipped as blank when the contrast is too low |
| Clean up | closing, then area filter | No opening: it would delete small dots |
| Lines | horizontal projection profile | Short bands are dot rows and join the nearest line |
| Components | `connectedComponentsWithStats` | One letter can be up to four components |
| Grouping | described below | |
| Tile | crop, longest side 26 px, centred on 32x32 | The training images go through the same function |

All lengths are relative to the measured stroke width or letter size, so the image scale matters little.
Every parameter is in [`arabicocr/config.py`](arabicocr/config.py) and was tuned on training letters only.

## The dot problem

In Arabic, dots are not decoration. ب ت ث share one body, and so do ج ح خ, or د ذ. A lost or misplaced
dot gives a *different valid letter*, and the CNN cannot notice. Four things make grouping hard:

- **A dot is a separate component.** Without grouping, only about 55% of the letters come out complete.
- **Size alone does not identify a dot.** An alef has little ink and a small د can be close in size to
  a hamza. The longest side is compared with the typical letter size, and a component standing alone in
  its columns is accepted as a letter at a lower limit.
- **The nearest body can be the wrong one.** The tail of ر or و sweeps under its neighbour. The cost is
  `distance to nearest ink + 0.6 * horizontal offset from the body's centre`, and a mark does not
  cross an empty column unless its own columns contain no letter body.
- **Pen lifts break bodies** (the stem of ط, the bar of ك). Bodies that share at least 75% of their
  columns are joined again.

![Benchmark](results/segmentation_benchmark.png)

With clear gaps the simple vertical projection profile is enough, and even marginally better. Once
letters overhang each other, no empty column is left between them and it falls to 75%, while component
grouping stays near 99%.

## Who wrote the test set?

The AHCD description says that training and test writers are exclusive. The files suggest otherwise:

- Training rows repeat 60 times the pattern *28 letters x 8*, test rows 60 times *28 letters x 2*.
  With 60 participants writing each letter 10 times, this looks like an 8 / 2 split *per writer*.
- Comparing simple handwriting statistics (ink, thickness, height, width per letter), test block *i* is
  most similar to training block *i* in **60 of 60** cases. Disjoint writers would give about 1.

This is strong evidence rather than proof, since the dataset has no writer IDs. The project therefore also
reports accuracy with whole writer blocks held out: 98.24% and 95.42% on two folds, 96.83% together. New
writers appear slightly harder on average, but two folds that far apart do not pin down the size of
the gap. The notebook runs all five folds on a GPU.

## Errors

![Confusion matrix](results/confusion_matrix_28class.png)

Of 72 errors, 37 are between letters that differ mainly by dots, such as ظ read as ط. Another 9 are
ذ and ز mixed up, which have the same dot and similar curves.

![Training curves](results/training_curves.png)

The checkpoint was chosen on six held-out training writers, not on the test set. Augmentation uses
rotation, shear, scale, shift and stroke thickness, but **no flips**.

## Limitations

- **Joined script is not supported.** Normal Arabic is cursive, and letters change shape by position. AHCD
  only has isolated forms, so the CNN would not know the pieces even after a perfect cut.
- `--cursive` cuts joined letters at baseline links in the projection profile. It is experimental: on 30
  printed words it found the right *number* of letters in 11 (`scripts/cursive_check.py`). Letters such as
  س, whose teeth resemble links, are cut too often.
- Touching letters are treated as one letter.
- Vowel marks (harakat) are grouped like dots and would confuse the CNN.
- No real photographs were tested; the composed pages only imitate uneven light, blur and noise.

## Dataset notes

- The CSV images are stored **transposed**. A plain `reshape(32, 32)` gives rotated, mirrored letters.
- The PNG files are upright but binarised, with thicker strokes, so they are not pixel-identical to the CSVs.
- Training row 6051 (an alef) is completely black.

## Layout

```
arabicocr/   config, segment, model, data, train, compose, evaluate, plots, pipeline, cli
notebooks/   self-contained Kaggle notebook (generated)
scripts/     notebook generator, cursive check
tests/       pytest suite on synthetic Arabic-style strokes
models/      trained checkpoint
results/     figures and evaluation.md of the run described above
samples/     lines composed from AHCD test letters
```

## Credits

A. El-Sawy, M. Loey, H. El-Bakry, "Arabic Handwritten Characters Recognition using Convolutional Neural
Network", WSEAS Transactions on Computer Research 5, 2017.
[Dataset repository](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset). The images in
`samples/` and `results/` contain letters from this dataset. Code: MIT license.
