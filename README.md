# Youth Mental Health and NEET Prediction — Bangladesh NCLS 2022

**Replication code for:**  
*Predicting Youth Mental Illness and NEET Status in Bangladesh: A Dual-Outcome Machine Learning Analysis of the National Child Labour Survey 2022*

Md. Jamil Hassan, Md. Kamal Uddin  
Department of Statistics and Data Science, Islamic University, Kushtia, Bangladesh  

---

## Repository Contents

| File | Description |
|------|-------------|
| `01_mental_illness_xgboost.R` | Mental illness prediction pipeline (XGBoost, Random Forest, Gradient Boosting, Logistic Regression; ROSE oversampling; SHAP analysis) |
| `02_neet_prediction.R` | NEET prediction pipeline (Gradient Boosting, Random Forest, Logistic Regression; permutation importance) |

---

## Data

The analysis uses microdata from the **Bangladesh National Child Labour Survey (NCLS) 2022**, conducted by the Bangladesh Bureau of Statistics (BBS) in collaboration with the International Labour Organization (ILO).

The microdata are **not publicly available** due to BBS/ILO data governance terms. Access can be requested from:  
**Bangladesh Bureau of Statistics (BBS):** http://www.bbs.gov.bd

---

## Requirements

R version 4.3 or later. Required packages:

```r
packages <- c("tidyverse", "caret", "randomForest", "gbm", "xgboost",
              "pROC", "ROSE", "mice", "shapviz", "SHAPforxgboost",
              "ggplot2", "ggpubr", "flextable", "officer", "scales",
              "corrplot", "tableone", "survey")

install.packages(packages, dependencies = TRUE)
```

---

## How to Reproduce

1. Obtain NCLS 2022 microdata from BBS and place as `ncls_data.csv` in your working directory.
2. Run `01_mental_illness_xgboost.R` for the mental illness prediction models and SHAP analysis.
3. Run `02_neet_prediction.R` for the NEET prediction models and permutation importance analysis.

All random seeds are set to `42` for reproducibility.

---

## Key Results

| Outcome | Best Model | AUC-ROC |
|---------|-----------|---------|
| Mental illness | XGBoost | 0.9227 |
| NEET status | Gradient Boosting | 0.6957 |

---

## License

Code is released under the [MIT License](LICENSE).

---

## Citation

If you use this code, please cite:

> Hassan MJ, Uddin MK. Predicting Youth Mental Illness and NEET Status in Bangladesh: A Dual-Outcome Machine Learning Analysis of the National Child Labour Survey 2022. *PLOS ONE*. (Under review).
