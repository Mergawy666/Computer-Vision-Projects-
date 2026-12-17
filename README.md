# Computer Vision Portfolio (CSE381 / CSE5635)

A complete 10-project Computer Vision portfolio progressing from classical OpenCV geometry and photogrammetry (**Tier 1**), through camera ISP and calibrated measurement pipelines (**Tier 2**), to deep transfer-learning classifiers with Grad-CAM explainability (**Tier 3**). Every project is packaged as a modular, tested Python repository evaluated on real-world photos, RAW sensor captures, or standard benchmark datasets.

---

## Repository Structure

```text
Computer-Vision-Projects-/
├── README.md
├── .gitignore
├── Tier-1/
│   ├── document-scanner/
│   ├── lane-detector/
│   ├── panorama-stitcher/
│   └── coin-counter/
├── Tier-2/
│   ├── fruit-sizer/
│   ├── pilgrim-id-rectifier/
│   └── isp-demo/
└── Tier-3/
    ├── crop-leaf-classifier/
    ├── arabic-ocr-classifier/
    └── medical-screening-classifier/
```

---

## Portfolio Overview

### Tier 1 — Classical Geometry, Photogrammetry & Video Pipelines

| # | Project | Core Pipeline | Real-World Evaluation & Highlights | Folder |
| :- | :--- | :--- | :--- | :--- |
| **01** | **Automatic Document & ID Scanner** | Canny edges → 4-corner contour detection → Homography `warpPerspective` → Adaptive thresholding | Tested on multi-angle phone photos of handwritten Arabic/English notes (3–5 px corner accuracy) | [`Tier-1/document-scanner`](./Tier-1/document-scanner) |
| **02** | **Ring-Road Lane & Vehicle-Edge Detector** | Trapezoidal ROI mask → HLS/Canny edge extraction → `HoughLinesP` + temporal smoothing | Evaluated on real dashcam road footage tracking yellow and white lane boundaries | [`Tier-1/lane-detector`](./Tier-1/lane-detector) |
| **03** | **Landmark & Campus Panorama Stitcher** | SIFT/ORB keypoints → Ratio test + RANSAC homography → Exposure compensation & blending | Stitched 3-image overlapping sunset sequence (744 & 1,020 inliers; 1.4/255 seam brightness step) | [`Tier-1/panorama-stitcher`](./Tier-1/panorama-stitcher) |
| **04** | **Egyptian Currency Coin Counter & Sorter** | Reference card scale calibration (85.6 × 53.98 mm) → `HoughCircles` → Diameter & HSV/LAB + center-hole checks | Identified 7 vintage & modern Egyptian coins (2 PT–50 PT) with exact `1.17 EGP` sum across 3 overhead photos | [`Tier-1/coin-counter`](./Tier-1/coin-counter) |

### Tier 2 — ISP Pipelines, Calibrated Measurement & Interactive Apps

| # | Project | Core Pipeline | Real-World Evaluation & Highlights | Folder |
| :- | :--- | :--- | :--- | :--- |
| **08** | **Photogrammetric Fruit & Produce Sizer** | Planar card scale + EXIF focal-length height correction → Produce segmentation → 3D-corrected dimensions (cm) + HSV ripeness grade | Evaluated on real overhead photos of produce next to a reference ID card | [`Tier-2/fruit-sizer`](./Tier-2/fruit-sizer) |
| **09** | **Pilgrim ID & Luggage-Tag Rectifier** | 4-corner homography rectification → Gray-World white balance + illumination shading correction + LAB CLAHE → Tesseract OCR | Evaluated on angled airport luggage tags; improved OCR accuracy from **46.8% → 96.7%** on shadow-degraded validation | [`Tier-2/pilgrim-id-rectifier`](./Tier-2/pilgrim-id-rectifier) |
| **11** | **Build-Your-Own-ISP Demo** | Bayer RAW mosaic → Black-level subtraction → Demosaicing → Interactive R/G/B white balance → Gamma correction + Gradio UI | Benchmarked against genuine 12-bit Nikon/Canon RAW sensor files and embedded camera JPEGs | [`Tier-2/isp-demo`](./Tier-2/isp-demo) |

### Tier 3 — Deep Transfer Learning & Explainable Vision

| # | Project | Core Pipeline | Real-World Evaluation & Highlights | Folder |
| :- | :--- | :--- | :--- | :--- |
| **13** | **Egyptian Crop Leaf-Disease Classifier** | Classical baseline (HSV/RGB histograms + Random Forest) vs. PyTorch transfer learning (`MobileNetV2`) + Grad-CAM | Trained on PlantVillage; Random Forest achieved **91.45%** accuracy vs. **89.50%** frozen MobileNetV2 (0.992 F1 on Yellow Leaf Curl Virus) | [`Tier-3/crop-leaf-classifier`](./Tier-3/crop-leaf-classifier) |
| **14** | **Arabic OCR Character/Word Classifier** | OpenCV Otsu thresholding + connected-components segmentation (with dot/diacritic grouping) → PyTorch 28-class CNN | Trained on AHCD (32×32 grayscale); achieved **97.86%** test accuracy across all 28 Arabic letters | [`Tier-3/arabic-ocr-classifier`](./Tier-3/arabic-ocr-classifier) |
| **18** | **Medical Imaging Screening Classifier** | PyTorch binary transfer learning (`ResNet18` / `MobileNetV2`) → Threshold calibration + Grad-CAM / occlusion heatmaps | Trained on Chest X-Ray Pneumonia dataset; achieved **0.957 ROC-AUC** and **98.5% pneumonia recall** across 624 test images | [`Tier-3/medical-screening-classifier`](./Tier-3/medical-screening-classifier) |

---

## How to Run Any Project

Each sub-project is self-contained with its own `README.md`, centralized `config.py`, `pytest` suite, and CLI entry point:

```bash
# Example: navigate into any project folder
cd Tier-1/coin-counter
pip install -r requirements.txt
pytest
```
