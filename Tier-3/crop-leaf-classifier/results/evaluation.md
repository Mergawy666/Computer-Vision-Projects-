# Tomato leaf disease: evaluation

**The best classical baseline (Random Forest) beats the CNN by 2.6 macro-F1 points.**

| Model | Accuracy | Macro-F1 | Training time (s) |
|---|---:|---:|---:|
| KNN | 90.18% | 0.9028 | 0.0 |
| Random Forest | 91.45% | 0.9177 | 7.8 |
| CNN (mobilenet_v2, frozen) | 89.50% | 0.8920 | 132.3 |

All models were scored on the same 1181 held-out images. Only the CNN was right on 70; only Random Forest was right on 93.
KNN and Random Forest times exclude 75.0 s of shared feature extraction. Device for the CNN: Tesla T4.

## F1 per class

| Class | Test images | Random Forest | CNN | Change |
|---|---:|---:|---:|---:|
| Bacterial spot | 125 | 0.924 | 0.939 | +0.016 |
| Early blight | 123 | 0.867 | 0.855 | -0.013 |
| Late blight | 122 | 0.909 | 0.858 | -0.051 |
| Leaf Mold | 123 | 0.930 | 0.933 | +0.003 |
| Septoria leaf spot | 121 | 0.911 | 0.829 | -0.082 |
| Spider mites Two-spotted spider mite | 130 | 0.845 | 0.865 | +0.020 |
| Target Spot | 122 | 0.899 | 0.838 | -0.060 |
| Yellow Leaf Curl Virus | 130 | 0.933 | 0.992 | +0.059 |
| Mosaic virus | 60 | 0.983 | 0.855 | -0.128 |
| Healthy | 125 | 0.976 | 0.955 | -0.021 |

## Most frequent CNN mistakes

- Spider mites Two-spotted spider mite predicted as Target Spot: 13
- Early blight predicted as Septoria leaf spot: 9
- Late blight predicted as Septoria leaf spot: 8
- Spider mites Two-spotted spider mite predicted as Mosaic virus: 7
- Early blight predicted as Bacterial spot: 6

## Protocol

- Split: 5240 train / 1213 validation / 1181 test images, stratified by class, seed 42.
- Blocks of 10 consecutive camera frames stay in one split, to limit leakage between photos of the same leaf.
- The baseline and the CNN epoch were chosen on validation macro-F1. The test set was used once.
- ImageNet-pretrained backbone: yes; 6 epochs; about 800 images per class at most.
- PlantVillage photos are single leaves on plain backgrounds. These scores do not predict accuracy on field photos.
