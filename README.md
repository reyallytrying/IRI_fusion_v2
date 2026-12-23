# IRI_fusion_v2 — Multimodal fusion of smartphone vibration and road images for IRI prediction

Final Year Project (Capstone 2). The pipeline predicts the **International Roughness Index (IRI)** of
road segments by fusing **smartphone vibration data (Class 3)** with **road images from a professional
survey (Class 1)**. The IRI labels come from the same Class 1 survey.

## Data

The raw data is **not included** in this repository (survey data and images are not ours to publish).
The scripts expect this layout:

```
data/
├── Combined Raw Class 3/vibration_samples_*.csv           smartphone export (one row per upload batch)
└── Combined Raw Class 1/
    ├── Numeric/{1m,10m,100m}/*.csv                         survey tables (the "1m" folder is 5 m spacing)
    └── <image folders>/*.jpg                               survey images
```

This repository contains **source code only**: no raw data and no outputs. Running the steps below
on the data creates all results, tables and figures in `output/`.

## Setup

Python 3.12, macOS (also runs on Linux/Windows).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.
Steps 8 and 21 download pretrained torchvision weights on first use (internet needed once).

## Pipeline (run in this order)

Every script reads only the raw data or files saved by earlier steps, writes to `output/`, and prints a
summary. Each file starts with a docstring explaining what it does and why.

| Step | Script | What it does |
|---|---|---|
| 1 | `step01_inspect_class3.py` | Profiles the raw phone export (rates, duplicates, units) |
| 2 | `step02_clean_class3.py` | Cleans phone data: duplicates, bursty timestamps, runs, units, gravity removal |
| 3 | `step03_class1.py` | Inspects and cleans the survey tables; daytime runs only; invalid/flagged rows; image check |
| 4 | `step04_daytime_summary.py` | IRI label distribution per location and lane |
| 5 | `step05_match_sessions.py` | Matches each phone run to a daytime survey lane by location and driving direction |
| 6 | `step06_align.py` | Places every phone reading on the daytime chainage; 10 m and 100 m segments |
| 7 | `step07_vibration_features.py` | Time-domain, frequency and wavelet vibration features per segment |
| 8 | `step08_images.py` | Links survey images to segments; EfficientNet-B0 embeddings (1,280 values) |
| 9 | `step09_assemble.py` | Joins label + vibration + image per segment (`output/fusion_report.md`) |
| 10 | `step10_baseline_setup.py` | Feature groups, inputs, models and leak-free pipeline (imported by later steps) |
| 11 | `step11_run_baselines.py` | Baselines with spatial-block and leave-one-location-out cross-validation |
| 12 | `step12_charts.py` | Baseline charts |
| 14 | `step14_attention_model.py` | Cross-attention fusion model with adaptive gating (PyTorch) |
| 15 | `step15_run_attention.py` | Trains and evaluates the attention model on the same folds |
| 16 | `step16_tune_classical.py` | Equal-effort tuning with nested cross-validation (RF, XGBoost, SVR) |
| 17 | `step17_mlp.py` | Tuned MLP |
| 18 | `step18_sequence_models.py` | 1D-CNN and CNN-LSTM on raw vibration sequences (100 m) |
| 19 | `step19_compare.py` | Final comparison; fold-by-fold and block-bootstrap test of fusion |
| 20 | `step20_ablation.py` | Feature-group ablation of the best fused model |
| 21 | `step21_robustness.py` | Occlusion detection, stratified errors, attention gate, image degradation |
| 22 | `step22_shap.py` | SHAP importance by modality and feature |
| 23 | `step23_error_analysis.py` | Errors by IRI range, surface, location, lane; largest errors |
| 24 | `step24_pipeline.py` | Integrated end-to-end pipeline: final models, prediction, GeoJSON and map |

(There is no step 13.) Steps 16–18 and 21 take hours on a laptop; each prints a time estimate first.

## Main results (10 m segments, spatial-block cross-validation)

| Input | Best model | RMSE (m/km) | R² |
|---|---|---|---|
| Mean only (baseline) | – | ≈ 3.1 | 0 |
| Vibration | Random Forest | 2.62 | 0.29 |
| Image | XGBoost | 2.79 | 0.20 |
| **Fused (concatenation)** | **XGBoost** | **2.54** | **0.33** |

- Removing the image features from the fused model raised RMSE by 0.12 m/km in all 5 folds (ablation, step 20).
- Deep models (MLP, attention fusion, 1D-CNN, CNN-LSTM) did not beat the tuned tree models at this dataset size.
- No model generalised to an unseen location (leave-one-location-out R² below 0).

Running steps 19–23 writes the full tables (`final_comparison.csv`, `fusion_test.csv`, `ablation.csv`,
`robustness.csv`, `shap_groups.csv`) and figures to `output/final/`.
