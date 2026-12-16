# Egyptian Crop Leaf-Disease Classifier

[![tests](https://github.com/Mergawy666/crop-leaf-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/Mergawy666/crop-leaf-classifier/actions/workflows/tests.yml)

Diagnoses tomato leaf diseases from a photo, and tests whether a pretrained CNN beats classical
computer vision on the same images. The code also supports potato. Both crops are widely grown in
Egypt.

**Finding: it did not.** On 1,181 held-out tomato leaves, a Random Forest on colour and texture
features scored 91.4% accuracy and the frozen MobileNetV2 scored 89.5%.

*Project #13, Computer Vision (CSE381 / CSE5635).*

| | Classical baseline | Deep model |
|---|---|---|
| Input | 128 × 128 image | 224 × 224 image |
| Features | RGB + HSV histograms, LBP, GLCM (designed by hand) | MobileNetV2 or ResNet18, pretrained on ImageNet, frozen |
| Classifier | KNN and Random Forest (scikit-learn) | Small trained head: 256 units, dropout (PyTorch) |
| Explanation | none | Grad-CAM heatmap |

## Results

<!-- results:start -->
Tomato, 10 classes, 1181 held-out test images, trained on Tesla T4.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| KNN | 90.18% | 0.9028 |
| **Random Forest** | **91.45%** | **0.9177** |
| CNN (mobilenet_v2, frozen) | 89.50% | 0.8920 |

CNN minus best classical baseline (Random Forest): -2.6 macro-F1 points. Full report: [results/evaluation.md](results/evaluation.md).

![Accuracy, macro-F1 and per-class F1](results/baseline_vs_cnn.png)

![Confusion matrices](results/confusion_matrix.png)

![Grad-CAM on test leaves](results/gradcam_leaves.png)
<!-- results:end -->

## Reading the result

### How big is the gap?

Small. The Random Forest got 1,080 of 1,181 test leaves right and the CNN 1,057. They disagreed on
163 leaves: the forest alone was right on 93, the CNN alone on 70. An exact McNemar test gives
p = 0.08, so this one split does not establish that the forest is truly better. It does show that
**this CNN brought no measurable gain over the baseline**.

### Where each model wins

| | F1, Random Forest | F1, CNN |
|---|---:|---:|
| Yellow Leaf Curl Virus | 0.933 | **0.992** |
| Spider mites | 0.845 | **0.865** |
| Bacterial spot | 0.924 | **0.939** |
| Target Spot | **0.899** | 0.838 |
| Septoria leaf spot | **0.911** | 0.829 |
| Mosaic virus (60 test leaves) | **0.983** | 0.855 |

The CNN's clearest win is Yellow Leaf Curl Virus, which changes the *shape* of the leaf. Its
clearest losses include the small-spot diseases: it labels 17 early and late blight leaves as
Septoria. Both models confuse spider mites with Target Spot more than any other pair.

### What a CNN can see that a histogram cannot

**A histogram counts pixels and forgets where they were.**
[`test_colour_histograms_cannot_see_spatial_layout`](tests/test_classical.py) shows this directly:
shuffle every pixel of a leaf and its colour features do not change. LBP and GLCM add texture a few
pixels wide, averaged over the whole image. A CNN keeps the layout and builds from edges to textures
to shapes, so curled edges or ringed lesions can become features. That is the usual reason to expect
CNNs to win, and it fits the leaf-curl result.

### Why that was not enough here

These are likely explanations. This run does not separate them.

- **The backbone was frozen.** Its filters come from ImageNet objects and never adapted to leaf
  lesions. Only the small head learned.
- **Training was short.** Training loss was still falling at epoch 6 (0.42 to 0.39), although
  validation macro-F1 had levelled off at about 0.88.
- **Fine detail gets averaged away.** The head sees one average over a 7 × 7 grid, which may dilute
  tiny spots.
- **PlantVillage suits colour features.** Single leaves on plain backgrounds under similar light
  make histograms unusually reliable. Background colour itself also leaks the label [2], and a
  whole-image histogram can use that. High baseline scores here may not survive outside the lab.

### What the Grad-CAM leaves show

One random test leaf per class: 8 of 10 correct. The heat is mostly on the leaf. It covers the
damaged tissue for early blight, but for late blight it peaks beside the lesion, for Septoria it
sits at the leaf centre and not on the spots, and for bacterial spot part of it spills onto the
background. Both mistakes, spider mites and Target Spot, are leaves with faint symptoms.

### Next experiment

Unfreeze the last backbone blocks with a low learning rate and train for longer, choosing settings
on the validation set only. This tests the first two explanations.

## Quick start

```bash
git clone https://github.com/Mergawy666/crop-leaf-classifier.git
cd crop-leaf-classifier
pip install -e ".[dev]"
pytest          # synthetic leaves only, no dataset needed
```

### Reproduce on Kaggle

The run above took 132 s of CNN training on a T4, plus 75 s of classical feature extraction.

1. On Kaggle, create a notebook and use **File > Import Notebook** to upload
   `notebooks/train_and_eval_kaggle.ipynb`.
2. **Add Input:** [abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
   or [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease). The folder is
   found automatically.
3. Set **Accelerator** to GPU T4 x2 and **Internet** to On, then **Run All**.
4. Download `crop-leaf-results.zip` from the Output tab and import it:

```bash
python -m leafclassifier import-results crop-leaf-results.zip
git add results models/cnn.pt README.md && git commit -m "Add Kaggle results"
```

To train locally instead: `python -m leafclassifier train --data path/to/PlantVillage --crop Potato`

### Diagnose one leaf

The trained tomato model is included as `models/cnn.pt` (10 MB).

```bash
python predict.py leaf.jpg --gradcam heatmap.png
```

The output has this form:

```
Tomato: <disease> (<confidence> confidence)
  otherwise <second choice> (<probability>)
  otherwise <third choice> (<probability>)
Grad-CAM saved to heatmap.png
```

Add `--json` for machine-readable output. From Python:

```python
from leafclassifier.inference import LeafPredictor

result = LeafPredictor("models/cnn.pt").predict("leaf.jpg")
print(result["disease"], result["confidence"])
```

Photograph **one leaf, centred, on a plain background**. The model always answers with one of the
classes it was trained on, even for a photo of something else, and its confidence is not
calibrated. Below 60% it prints a warning.

## How the comparison is kept fair

- **Same images.** All models share one stratified 70 / 15 / 15 split.
- **No choosing on the test set.** The better baseline and the best CNN epoch are picked on
  validation macro-F1.
- **Less leakage.** PlantVillage has several photos of the same leaf. A random split puts
  near-copies in both train and test and inflates scores. Here, blocks of 10 consecutive camera
  frames (read from the file names) stay together, as do offline-augmented copies. This is a
  heuristic, so some leakage can remain at block edges.
- **Macro-F1 beside accuracy**, so rare classes count as much as common ones.

## Limitations

- **Lab photos, not fields.** In the original PlantVillage study, accuracy fell from 99.35% on
  held-out images to 31.4% on images taken under different conditions [1]. Expect a similar problem
  on photos from an Egyptian field. PlantVillage was not collected in Egypt, so local photos are
  needed before any real use.
- **The background gives hints.** A model shown only 8 background pixels reached 49.0% accuracy on
  the 38 classes, against 2.6% for guessing [2]. Both models here may
  benefit from this.
- **Grad-CAM is coarse.** The heatmap is 7 × 7 cells stretched to full size. It shows a region, not
  a lesion outline.

## Repository

```
leafclassifier/    config.py      every tunable number
                   data.py        dataset discovery, leakage-aware split
                   classical.py   histogram and texture features, KNN, Random Forest
                   cnn.py         frozen backbone, head, training loop, checkpoints
                   gradcam.py     heatmaps
                   evaluate.py    metrics, figures, report
                   pipeline.py    experiment stages shared by the CLI and the notebook
                   inference.py   single-photo prediction
                   repo.py        imports Kaggle results into this README
                   cli.py         train / predict / import-results
notebooks/         self-contained Kaggle notebook (generated, do not edit by hand)
scripts/           build_notebook.py regenerates it after a change to the package
tests/             pytest suite on synthetic leaves, including a full notebook run
predict.py         single-photo inference script
```

## References

1. Mohanty, Hughes, Salathé. [Using Deep Learning for Image-Based Plant Disease Detection](https://arxiv.org/abs/1604.03169). 2016.
2. Noyan. [Uncovering bias in the PlantVillage dataset](https://arxiv.org/abs/2206.04374). 2022.
3. Selvaraju et al. [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391). 2017.
4. Sandler et al. [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381). 2018.

Code: [MIT](LICENSE). PlantVillage has its own terms; see the dataset page.
