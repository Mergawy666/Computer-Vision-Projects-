# Evaluation

`resnet18`, frozen backbone (weights: imagenet), 224 px input, 12 epochs, seed 42. Kept epoch 8. Ran on Tesla T4 in 2.1 min with PyTorch 2.11.0+cu130.

PNEUMONIA is the positive class. This is a coursework model, not a medical device.

## Headline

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

Intervals resample patients, not images (1000 draws).

Moving from 0.50 to the screening threshold of 0.660 gives 7 more missed pneumonias and 24 fewer false alarms on the 624 test images.

The threshold was chosen on validation images to reach 95% recall. On the test set that target **held**: recall is 96.7%. Specificity went from 99.0% on validation to 74.8% on test.

![Confusion matrices](confusion_matrix.png)

![Threshold trade-off](threshold_tradeoff.png)

## Data

| Split | NORMAL | PNEUMONIA | Patient IDs | Used for |
|---|---|---|---|---|
| Training | 1157 | 3311 | 2452 | fitting the head |
| Validation | 192 | 572 | 409 | picking the epoch and the threshold |
| Test | 234 | 390 | 427 | this report only |

The official 16-image validation folder is too small to choose a threshold from, so train and val were pooled and
re-split by patient ID. The official test folder was not changed.

**170 patient IDs appear both in the test folder and in training/validation**, covering 320 test images. The dataset does not say whether a repeated ID is the same child, so treat this as possible leakage. On the 304 test images without a repeated ID, recall is 0.957, specificity 0.748 and ROC-AUC 0.950.

## What a flag would be worth in practice

In this test set 62% of images show pneumonia. A screening
population usually has far fewer, and precision falls with prevalence even if recall and specificity stay the same:

| Pneumonia prevalence | PPV | NPV | Missed per 1,000 screened | False alarms per 1,000 screened |
|---|---|---|---|---|
| 1% | 3.7% | 99.95% | 0.3 | 250 |
| 5% | 16.8% | 99.77% | 1.7 | 240 |
| 10% | 29.9% | 99.51% | 3.3 | 227 |
| 30% | 62.2% | 98.13% | 10.0 | 176 |

This is arithmetic from the test-set recall and specificity, not a measurement on a real population.

## Errors at the screening threshold

13 missed pneumonias and 59 false alarms. All are listed in [`misclassified.csv`](misclassified.csv).

| File-name group | Test images | Wrong | Classified correctly |
|---|---|---|---|
| normal | 234 | 59 | 74.8% |
| bacteria | 242 | 11 | 95.5% |
| virus | 148 | 2 | 98.6% |

### Most confident misses (false negatives)

| File | Group | P(pneumonia) |
|---|---|---|
| `PNEUMONIA/person15_virus_46.jpeg` | virus | 0.109 |
| `PNEUMONIA/person154_bacteria_728.jpeg` | bacteria | 0.113 |
| `PNEUMONIA/person117_bacteria_557.jpeg` | bacteria | 0.141 |
| `PNEUMONIA/person127_bacteria_604.jpeg` | bacteria | 0.142 |
| `PNEUMONIA/person173_bacteria_831.jpeg` | bacteria | 0.454 |
| `PNEUMONIA/person16_virus_47.jpeg` | virus | 0.494 |
| `PNEUMONIA/person122_bacteria_581.jpeg` | bacteria | 0.514 |
| `PNEUMONIA/person85_bacteria_419.jpeg` | bacteria | 0.546 |

### Most confident false alarms (false positives)

| File | Group | P(pneumonia) |
|---|---|---|
| `NORMAL/NORMAL2-IM-0256-0001.jpeg` | normal | 1.000 |
| `NORMAL/IM-0022-0001.jpeg` | normal | 0.999 |
| `NORMAL/NORMAL2-IM-0232-0001.jpeg` | normal | 0.996 |
| `NORMAL/IM-0073-0001.jpeg` | normal | 0.993 |
| `NORMAL/NORMAL2-IM-0233-0001.jpeg` | normal | 0.990 |
| `NORMAL/NORMAL2-IM-0349-0001.jpeg` | normal | 0.985 |
| `NORMAL/NORMAL2-IM-0219-0001.jpeg` | normal | 0.981 |
| `NORMAL/NORMAL2-IM-0210-0001.jpeg` | normal | 0.975 |

## Where the model looked

![Grad-CAM and occlusion](gradcam_grid.png)

True positives shown are the ones closest to the median score; errors shown are the most confident ones. They were
picked by that rule, not by eye. On a false negative the map shows what supported NORMAL.

| Outcome | Images with a map | Mean Grad-CAM heat in the outer frame |
|---|---|---|
| TP | 377 | 51.4% |
| FP | 59 | 56.2% |
| FN | 13 | 41.3% |
| TN | 175 | 36.8% |
| *Heat spread evenly* |  | *51.0%* |

The outer frame is the outermost 15% on each side, which holds mostly shoulders, abdomen,
markers and background. A share near or above the even-spread line means the model is not concentrating on the chest.
A low share does not prove it is using the lungs: no lung masks were used here.

![Training curves](training_curves.png)
