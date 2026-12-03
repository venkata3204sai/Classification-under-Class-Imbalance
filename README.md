# Wine Quality Classification under Class Imbalance

**Baseline vs. SMOTE-balanced pipelines** on the UCI White Wine Quality dataset.
Coursework for *Machine Learning (DV2638)*, Assignment 1.

The white wine quality labels (3–9) are heavily imbalanced: classes 5, 6 and 7 make up ~92% of the data, so always predicting class 6 already scores ~45% accuracy. This project compares standard classifiers against the same classifiers with SMOTE oversampling, using **macro-F1** as the main metric.

## What's in the notebook

`WhiteWine.ipynb` walks through:

1. **Exploratory data analysis**: class distribution, correlations, feature ranges and outliers
2. **Cleaning**: removes 937 exact-duplicate rows (3,961 samples remain) to avoid train/test leakage
3. **Splitting**: stratified 80/20 train/test split
4. **Pipelines**: `StandardScaler` → optional `SMOTE` → classifier (Logistic Regression, Random Forest), built with `imblearn.pipeline.Pipeline` so SMOTE runs only on training folds
5. **Model selection**: repeated stratified k-fold CV (3 folds × 10 repeats) on the training set
6. **Final evaluation**: held-out test set, plus a comparison of baseline and balanced models

## Results

| Model | CV macro-F1 | Test macro-F1 |
|---|---|---|
| Random Forest (imbalanced baseline) | n/a | ~0.279 |
| **Random Forest + SMOTE** (selected) | **~0.293** | **~0.286** |

Random Forest + SMOTE has the best cross-validated macro-F1 and is chosen as the final model. Step 8 of the notebook covers the full comparison.

## Setup

**Conda (recommended)**

```bash
conda env create -f environment.yml
conda activate mllab
```

**pip**

```bash
pip install pandas numpy scipy scikit-learn imbalanced-learn seaborn matplotlib jupyter
```

## Data

The dataset is not included in this repository. Download it from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality) and place the white wine file here:

```
wine+quality/winequality-white.csv
```

## Running

Open `WhiteWine.ipynb` in Jupyter or VS Code, select the `mllab` kernel, and run all cells. It takes about 1–2 minutes; the cross-validation cells are the slowest.

All randomness is seeded (`random_state=42`), so results should be reproducible.
