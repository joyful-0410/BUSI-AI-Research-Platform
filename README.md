# BUSI Breast Ultrasound AI Research Platform

An AI-assisted research platform for three-class breast ultrasound image classification and model-attention visualization using the public BUSI dataset.

**Live Demo:** https://busi-ai-research-platform.onrender.com

> **Research prototype only.** This project has not been clinically validated and must not be used for diagnosis, treatment decisions, or medical advice.

## 1. Project Overview

This project combines deep learning and web application development to build an interactive breast ultrasound image analysis platform.

Users can upload an ultrasound image and view:
- Predicted class: benign, malignant, or normal.
- Class probability distribution.
- Grad-CAM attention heatmap.
- Grad-CAM overlay on the original image.

**Research Topic:**

*Effect of Annotation Artifacts on Deep Learning Classification Performance and Model Attention in Breast Ultrasound Images*

## 2. Platform Screenshots

### Image Classification Interface

![Homepage](docs/homepage.png)

### Prediction and Grad-CAM Visualization

![Grad-CAM Result](docs/gradcam-result.png)

### Research Dashboard

![Research Dashboard](docs/research-dashboard.png)

![Research Dashboard - Analysis](docs/research-dashboard%281%29.png)

![Research Dashboard - Further Analysis](docs/research-dashboard%282%29.png)

## 3. Features

- Three-class breast ultrasound image classification.
- Class probability visualization.
- Grad-CAM heatmap generation.
- Grad-CAM overlay visualization.
- Lesion-mask and model-attention overlap analysis.
- Research dashboard with model evaluation metrics.
- Exploratory image artifact annotation analysis.

## 4. Dataset

The project uses the public Breast Ultrasound Images (BUSI) dataset.

| Class | Images |
|---|---:|
| Benign | 437 |
| Malignant | 210 |
| Normal | 133 |
| **Total** | **780** |

Two exact-duplicate images across classes were excluded.

### Dataset Split

| Split | Images |
|---|---:|
| Training | 481 |
| Validation | 104 |
| Test | 104 |
| Artifact-analysis holdout | 89 |
| Excluded | 2 |

The 89-image artifact-analysis holdout was reviewed by one annotator. These labels are exploratory and are not estimates of artifact prevalence in the full BUSI dataset.

### Dataset Notes

- BUSI lesion masks represent lesion regions, not text, caliper, Doppler, or other artifact regions.
- Reliable patient-level identifiers were unavailable; patient-level independence cannot be guaranteed.
- This project does not perform pixel-level artifact removal.
- The original BUSI image dataset is not included in this repository.

## 5. Model and Training

| Setting | Value |
|---|---|
| Architecture | ImageNet-pretrained ResNet18 |
| Framework | PyTorch |
| Input size | 224 × 224 RGB |
| Classes | Benign, Malignant, Normal |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁴ |
| Maximum epochs | 30 |
| Checkpoint selection | Best validation Macro F1 |
| Best epoch | 19 |

**Model checkpoint:** `backend/best_resnet18.pth`

## 6. Test-set Performance

Evaluation was performed once on a held-out test set of 104 images.

| Metric | Result |
|---|---:|
| Accuracy | 80.77% |
| Macro Precision | 79.36% |
| Macro Recall | 76.73% |
| Macro F1 | 77.91% |

### Class-level Recall

| Class | Correct / Total | Recall |
|---|---:|---:|
| Benign | 54 / 61 | 88.52% |
| Malignant | 18 / 27 | 66.67% |
| Normal | 12 / 16 | 75.00% |

The malignant class had the lowest recall. Some malignant images were predicted as benign, which is an important limitation.

## 7. Grad-CAM and Lesion-mask Analysis

The application presents three visualizations:

1. Original ultrasound image.
2. Grad-CAM heatmap overlaid on the original image.
3. Standalone attention heatmap.

Grad-CAM visualizes image regions associated with a model prediction. It is not a lesion segmentation result, proof of causal reasoning, or a clinical explanation.

In the exploratory holdout analysis:
- 89 images were reviewed.
- 59 images had non-empty lesion masks suitable for attention-overlap analysis.
- Top-20% Dice and lesion-attention recall differed between correct and incorrect predictions in this exploratory sample.

These results require further validation and should be interpreted cautiously because of the small sample size and unadjusted analyses.

## 8. Image Artifact Review

A single annotator reviewed 89 exploratory holdout images.

| Artifact Type | Present | Absent | Uncertain |
|---|---:|---:|---:|
| Text | 56 | 31 | 2 |
| Calipers | 11 | 78 | 0 |
| Doppler | 0 | 89 | 0 |
| Other | 0 | 89 | 0 |

A small, high-specificity OCR candidate subset was also explored.

No predicted class changed in the seven-image subset after the tested text-region occlusion. This pilot is too small to establish that text annotations have no effect on model predictions.

## 9. Technology Stack

- Python
- PyTorch
- Torchvision
- ResNet18
- Grad-CAM
- FastAPI
- HTML, CSS, JavaScript
- Git and GitHub
- Render

## 10. Project Structure

```text
BUSI_AI_Research_Platform_v0.7/
├── backend/
│   ├── app.py
│   ├── best_resnet18.pth
│   └── model_metadata.json
├── frontend/
│   ├── index.html
│   ├── research.html
│   ├── style.css
│   └── app.js
├── reports/
│   ├── artifact_holdout_predictions_gradcam.csv
│   ├── artifact_summary.csv
│   ├── BUSI_dataset_split_manifest_v2.csv
│   ├── gradcam_correctness_summary.csv
│   ├── resnet18_test_classification_report.csv
│   ├── resnet18_test_confusion_matrix.csv
│   ├── resnet18_test_predictions.csv
│   └── test_set_summary.csv
├── docs/
│   ├── homepage.png
│   ├── gradcam-result.png
│   ├── research-dashboard.png
│   ├── research-dashboard(1).png
│   └── research-dashboard(2).png
├── research/
├── requirements.txt
├── run_windows.ps1
├── setup_windows.ps1
├── README.md
└── CHANGELOG.md
```

## 11. Run Locally

### Requirements

- Python
- Git
- Compatible PyTorch and Torchvision installation

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd BUSI_AI_Research_Platform_v0.7
```

### Create Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

Install a compatible CPU build of PyTorch and Torchvision if needed:

```powershell
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

### Start the Application

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8005
```

Open `http://127.0.0.1:8005` in your browser.

## 12. Research Limitations

- This is a research prototype trained and evaluated on BUSI; it has not undergone external clinical validation.
- The test set contains 104 images and may not represent other hospitals, devices, or populations.
- Patient-level data independence cannot be guaranteed because reliable patient-level identifiers were unavailable.
- Artifact review was conducted by one annotator on 89 exploratory holdout images; there was no independent second-reader assessment.
- BUSI lesion masks are not artifact masks.
- Grad-CAM is an approximate attention visualization, not a causal explanation or segmentation output.
- Top-20% overlap metrics depend on the selected threshold and lesion-mask characteristics.
- The OCR occlusion pilot involved only seven candidate images and cannot support a general conclusion about text annotations.
- The platform must not be used for clinical diagnosis or treatment decisions.

## 13. Future Work

- External validation on an independent ultrasound dataset.
- More robust evaluation using patient-level identifiers where available.
- Independent review of artifact annotations.
- Larger and better-controlled artifact intervention experiments.
- Improved calibration and further analysis of malignant false-negative cases.

## Disclaimer

This project is for academic research, educational demonstration, and portfolio purposes only. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Medical decisions must be made with qualified healthcare professionals.
