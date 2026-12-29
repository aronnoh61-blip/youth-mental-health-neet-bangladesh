# Analysis code: psychosocial distress symptoms among working children, NCLS 2022 (version 2)

Code for the paper *Predicting psychosocial distress symptoms among working children in Bangladesh: a machine learning analysis of the National Child Labour Survey 2022* (Hasan and Uddin).

**Version 2 supersedes version 1.** The outcome definition and the analytic sample were corrected, the NEET analysis was removed, and the validation pipeline was rebuilt.

## Data are not included
The unit-record microdata of the National Child Labour Survey (NCLS) 2022 belong to the Bangladesh Bureau of Statistics (BBS) and cannot be redistributed under the BBS/ILO data governance terms. Request them from the Bangladesh Bureau of Statistics, Statistics and Informatics Division, Ministry of Planning, Parishankhyan Bhaban, E-27/A, Agargaon, Dhaka-1207 (www.bbs.gov.bd). This repository contains no data and no credentials.

## Files
| File | Purpose |
|---|---|
| `unified_cv_mental_illness.R` | Builds the analytic sample, fits logistic regression, random forest, gradient boosting and XGBoost with one stratified 5-fold cross-validation, PSU-grouped cross-validation, leave-one-division-out validation, SHAP, figures and tables |
| `02_survey_weighted_estimates.R` | Survey-weighted prevalence (PSU clusters), weighted checks against the official report, item-level descriptives |
| `S1_variable_dictionary.csv` | Dictionary of the 32 predictors |

## Software
R 4.6.0; xgboost 3.2.1.1, ranger 0.18.0, gbm 2.3.1, pROC 1.19.1, mice 3.19.0, ROSE 0.0-4, ggplot2 4.0.3, shapviz 0.10.4, survey. Seed 42 is used throughout.

## How to run
1. Obtain the NCLS 2022 microdata csv from BBS and save it locally.
2. Main analysis (all 32 predictors):
```r
DATA_PATH <- "path/to/NCLS22_Microdata_FINAL_RAW.csv"
OUT_DIR   <- "results_main"
source("unified_cv_mental_illness.R")
```
3. Sensitivity analyses (run separately, each with its own `OUT_DIR`):
```r
DROP_FEATURES <- "any_injury_violence"                                   # same questionnaire section as the outcome
DROP_FEATURES <- c("cls_head","edu_sex_head_all","educ_level","training","migrtn")  # unverified definitions
```
4. Survey-weighted estimates:
```r
DATA_PATH <- "path/to/NCLS22_Microdata_FINAL_RAW.csv"
source("02_survey_weighted_estimates.R")
```

## Outcome definition
Children aged 5-17 years who answered the psychosocial items (HAZ.40-HAZ.45). Outcome = "yes" to at least one of HAZ.40-HAZ.43 (headaches/stomach-aches/sickness; tiredness; unhappy/tearful; worried/nervous); "no" to all four = 0; children with only "don't know"/"refused" answers are excluded. The pre-derived microdata indicator `mentalsickness_exists` is not used because it also counts "yes" to the protective items HAZ.44-HAZ.45.

## Licence
MIT (see `LICENSE`).
