# Heart Disease Prediction — ML Project

## 1. Project Overview
This project builds and compares machine learning models to predict whether a patient has heart disease (`target`: `1` = Disease, `0` = No Disease) using clinical features from the Heart Disease Dataset (`heart.csv`).

- **Problem Type:** Binary Classification
- **Primary Evaluation Metrics:** **Recall** and **F1-Score** (with **ROC-AUC** as support), prioritizing the reduction of False Negatives in a healthcare context.

## 2. Dataset & Preprocessing
- **Dataset:** `heart.csv` (1,025 rows, 14 columns, 0 missing values).
- **Target Balance:** `1`: 51.3% | `0`: 48.7%
- **Split Strategy:** Stratified Train / Validation / Test split (`70%` / `15%` / `15%` → `717` / `154` / `154`).
- **Pipeline (`ColumnTransformer`):**
  - Numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): Median Imputer + `StandardScaler`
  - Categorical features: Most Frequent Imputer + `OneHotEncoder(handle_unknown="ignore")`

## 3. Model Comparison (Validation Set)
| Model | Accuracy | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Gradient Boosting** | 0.9675 | 0.9873 | 0.9689 | 0.9887 |
| **SVC** | 0.9545 | 0.9620 | 0.9560 | 0.9809 |
| **Logistic Regression** | 0.8636 | 0.8608 | 0.8662 | 0.9499 |
| **KNN** | 0.8571 | 0.8354 | 0.8571 | 0.9591 |

## 4. Final Test Evaluation (Random Forest — 154 Samples)
- **Accuracy:** 0.9805
- **Recall:** 0.9620
- **F1-Score:** 0.9806
- **ROC-AUC:** 0.9916
- **Confusion Matrix:** `75 TN`, `0 FP`, `3 FN`, `76 TP`

## 5. Key Limitation & Future Work
- **Duplicate Rows:** Inspection revealed **723 duplicate rows** out of 1,025 records in `heart.csv`, which can inflate performance via partial data leakage under random splitting.
- **Next Steps:**
  1. Remove duplicate records **before** splitting (`deduplicated split`) for a stricter generalization test.
  2. Apply **Threshold Tuning** to further minimize the remaining `3 False Negatives`.

## 6. How to Run
1. Open `Heart_Disease_ML_Project.ipynb` in Google Colab or Jupyter.
2. Upload `heart.csv` to the working directory.
3. Run all cells sequentially.
