# Concrete Slump Prediction — Comparative Regression Analysis
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%208%20Models-blue)](https://scikit-learn.org)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Concrete%20Slump%20(included)-orange)]()

## Business Problem

> *Concrete mix design requires precise ingredient ratios — small composition changes significantly affect workability (slump) and strength. Predictive models let civil engineers optimise mixes computationally rather than through costly physical trials.*

This project evaluates 8 regression models on the UCI Concrete Slump Test dataset (103 samples), comparing accuracy and generalisability to identify the best approach for predicting concrete workability from mix composition.

## Key Outputs

![Model Comparison Dashboard](outputs/01_model_comparison.png)

![Residual Analysis](outputs/02_residual_analysis.png)

## Model Results

| Model | RMSE (cm) | R² | CV R² |
|-------|----------|-----|-------|
| SVR (RBF kernel) | **5.24** | **0.478** | 0.040 |
| Random Forest | 5.87 | 0.345 | 0.193 |
| KNN | 6.23 | 0.263 | 0.021 |
| Linear Regression | 6.24 | 0.261 | 0.089 |
| Ridge | 6.24 | 0.259 | 0.117 |
| Lasso | 6.61 | 0.170 | 0.125 |
| Gradient Boosting | 6.95 | 0.083 | 0.033 |
| Decision Tree | 10.83 | -1.228 | -0.335 |

> SVR achieves best test R² (0.478). Random Forest shows strongest cross-validation consistency (CV R²=0.193), suggesting better generalisation for unseen compositions.

All numbers above are reproducible: run `python analysis.py` with the included
`slump_test.data` (real UCI dataset, committed in this repo) and compare its printed summary
table to this one. Gradient Boosting can drift by a few hundredths between scikit-learn
versions; the rest is deterministic (fixed `random_state=42` split).

## Dataset

| Attribute | Details |
|-----------|---------|
| Source | UCI Machine Learning Repository |
| Samples | 103 concrete mix experiments |
| Features | Cement, Slag, Fly ash, Water, SP, Coarse Aggr., Fine Aggr. |
| Targets | Slump (cm), Flow (cm), Compressive Strength (28-day MPa) |
| File | `slump_test.data` — included in repo, no download needed |

## Quickstart

```bash
git clone https://github.com/Shreya-Macherla/Simulation-of-Concrete-Slump-Prediction-Model-using-Data-Science-Techniques
cd Simulation-of-Concrete-Slump-Prediction-Model-using-Data-Science-Techniques
pip install -r requirements.txt
python analysis.py                               # generates model comparison charts
jupyter notebook Shreya_concrete_slump_test.ipynb  # original full analysis
```

## Repository Structure

```
Simulation-of-Concrete-Slump-Prediction-Model-using-Data-Science-Techniques/
├── analysis.py                          # 8-model comparison pipeline + output charts
├── shreya_concrete_slump_test.py        # Original analysis script
├── Shreya_concrete_slump_test.ipynb     # Full Jupyter notebook
├── slump_test.data                      # UCI dataset (103 samples, included)
├── slump_test.names                     # Dataset feature descriptions
├── outputs/
│   ├── 01_model_comparison.png          # R² comparison + feature importance
│   └── 02_residual_analysis.png         # Residual plots for top 3 models
├── requirements.txt
└── README.md
```

## Tools

`Python 3.8` `scikit-learn` `Pandas` `NumPy` `Matplotlib` `Seaborn`
