# BUSI Research & AI Analysis Platform

**Version 0.6 · Research prototype**

A local web application for three-class BUSI breast-ultrasound image classification, Grad-CAM visualization, optional lesion-mask comparison, and presentation of the project's research findings.

> **Research use only. Not a medical device.** Model outputs are not diagnoses and must not be used for clinical decisions.

## What is included

- `backend/`: FastAPI inference API, ResNet18 checkpoint, image screening, Grad-CAM and lesion-mask comparison.
- `frontend/`: browser interface and research dashboard.
- `research/`: project question, methods, results and limitations in a form suitable for a poster or technical interview.
- `reports/`: compact, human-readable aggregate result tables. These are summary data, not per-image records.
- `requirements.txt`: Python web/API dependencies. PyTorch and torchvision must be installed separately for the target CPU/CUDA environment.

## Main functions

| Route | Function |
|---|---|
| `/` | Upload an image, view the three-class prediction and probability distribution, inspect Grad-CAM, and optionally compare attention with a matching BUSI lesion mask. |
| `/research` | View the held-out test performance, training setup, exploratory Grad-CAM analysis, artifact-label summaries and text-occlusion pilot findings. |
| `/api/health` | Check whether the model can be loaded and see the active compute device. |
| `/api/research-summary` | Retrieve the compact research summary as JSON. |

## Run on Windows

Open PowerShell in this project folder.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, run this once in the current PowerShell session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Install PyTorch and torchvision

Install a compatible pair for your computer from the official PyTorch installation selector. Choose CPU or the CUDA version that matches your NVIDIA driver. Then install the remaining packages:

```powershell
pip install -r requirements.txt
```

### 3. Start the web application

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8002
```

Open:

- http://127.0.0.1:8002/
- http://127.0.0.1:8002/research
- http://127.0.0.1:8002/docs

If port 8002 is occupied, replace it with another port, such as 8003.

## BUSI data and lesion masks

The BUSI dataset is **not included** in this repository. Obtain it independently and follow its applicable terms of use. The application expects this layout for automatic mask lookup:

```text
data/
└── BUSI/
    ├── benign/
    ├── malignant/
    └── normal/
```

The default lookup path is the sibling folder `data/BUSI` one level above this project directory (matching the original local development layout). To use another location, set `BUSI_DATA_DIR` before starting the server:

```powershell
$env:BUSI_DATA_DIR = "D:\path\to\BUSI"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8002
```

Only original image filenames with corresponding `*_mask*.png` files can be compared automatically. BUSI masks are **lesion masks**, not masks for text, calipers or other image artifacts.

## Model and reproducibility notes

- Architecture: ImageNet-pretrained ResNet18, three output classes (`benign`, `malignant`, `normal`).
- Input: resized to 224 × 224 and normalized with ImageNet mean and standard deviation.
- Checkpoint: `backend/best_resnet18.pth`.
- The research dashboard reads the aggregate CSV files in `reports/` through `/api/research-summary` at runtime. It does not retrain the network or recompute statistics from per-image raw observations.
- Aggregate values are documented in `research/results.md` and `reports/`. The shipped CSVs are aggregate summary tables. The original per-image records are not required for the displayed aggregate dashboard, but this project does not claim to reproduce statistical tests from raw observations at runtime.

## Important interpretation limits

- The image screening is a heuristic check for obvious image characteristics. It is **not** a trained out-of-distribution detector and cannot prove an upload is a breast ultrasound image.
- A prediction confidence is the model's softmax score, not a calibrated clinical probability.
- Grad-CAM is an approximate visualization of model sensitivity, not a lesion segmentation map or causal explanation.
- Top-20% Dice/recall depend on the chosen threshold and lesion-mask size.
- The 89-image artifact review is an exploratory holdout, not a representative sample; one annotator performed the review.
- The OCR masking pilot contains only seven candidate images.
- No reliable patient-level identifiers were available; do not describe the split as patient-level.
- No independent external dataset validation or clinical validation was performed.

## Suggested GitHub publication checklist

1. Confirm that you are allowed to redistribute the model checkpoint. If uncertain, publish the source code and provide instructions for obtaining the checkpoint separately.
2. Do not upload BUSI source images or masks unless the dataset terms explicitly permit redistribution.
3. Keep private/local datasets, virtual environments, caches and personal paths out of Git.
4. Add your own project author, university/course details and a citation to the BUSI dataset source before public release.
5. Select a repository license only after checking the rights for the code, model weights and any third-party assets. No license is added automatically in this project.

## Project structure

```text
BUSI_AI_Research_Platform/
├── backend/
│   ├── app.py
│   └── best_resnet18.pth
├── frontend/
│   ├── index.html
│   ├── research.html
│   ├── app.js
│   └── style.css
├── research/
│   ├── research_questions.md
│   ├── methodology.md
│   ├── results.md
│   └── limitations.md
├── reports/
│   ├── test_set_summary.csv
│   ├── gradcam_correctness_summary.csv
│   └── artifact_summary.csv
├── .gitignore
├── requirements.txt
└── README.md
```


## v0.6 updates

- The `/research` dashboard now fetches its displayed test metrics, Grad-CAM group summaries and artifact counts from `reports/*.csv` via the FastAPI endpoint.
- Added `/api/research-data-status` to report whether the three required summary CSV files are present.
- The dashboard displays a data-source status instead of implying that the values are recalculated from raw per-image observations.
- AI prediction, Grad-CAM generation and optional lesion-mask comparison are retained from v0.5.

### Required dashboard CSV files

- `reports/test_set_summary.csv`
- `reports/gradcam_correctness_summary.csv`
- `reports/artifact_summary.csv`

If one is missing, restore it from the original project reports folder. Do not replace missing raw observations with fabricated values.
