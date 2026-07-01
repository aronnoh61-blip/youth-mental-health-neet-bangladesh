# ============================================================
# DATA LOADING — আগে এটা run করুন
# ============================================================

# আপনার CSV file-এর path দিন
df <- read.csv("your_data.csv")   # ← এখানে আপনার actual file path

# Check করুন
head(df)
names(df)
dim(df)

# Outcome এবং features set করুন
outcome  <- "mentalsickness_exists"
features <- setdiff(names(df), outcome)

X <- df[, features]
y <- df[[outcome]]

# Verify
cat("Total observations:", nrow(df), "\n")
cat("Total features:", ncol(X), "\n")
cat("Outcome distribution:\n")
table(y)
# Windows হলে:
df <- read.csv("C:/Users/yourname/data/ncls_data.csv")

# বা R project folder-এ থাকলে:
df <- read.csv("ncls_data.csv")

# Step 1: আপনার R এখন কোথায় কাজ করছে দেখুন
getwd()

# Step 2: সেই folder-এ কী কী file আছে দেখুন
list.files()

# data folder-এ কী আছে দেখুন
list.files("data")

# RData load করুন
load("mental_health_neet_models.RData")

# কী কী object আছে দেখুন
ls()

# Data set করুন
outcome  <- "mentalsickness_exists"
features <- setdiff(names(df_imp), outcome)

X <- df_imp[, features]
y <- df_imp[[outcome]]

# Verify
cat("Total observations:", nrow(df_imp), "\n")
cat("Total features:", ncol(X), "\n")
cat("Outcome distribution:\n")
table(y)

# y কে binary 0/1 করুন
y <- ifelse(y == "Yes", 1, 0)

# Verify
table(y)
# 0: 53643, 1: 2429 হওয়ার কথা

cat("Positive rate:", round(mean(y), 4), "\n")
# Character columns দেখুন
char_cols <- names(X)[sapply(X, is.character)]
cat("Character columns:\n")
print(char_cols)

# সব character/factor কে numeric করুন
X_num <- X
for (col in names(X_num)) {
  if (is.character(X_num[[col]]) | is.factor(X_num[[col]])) {
    X_num[[col]] <- as.numeric(as.factor(X_num[[col]]))
  }
}

# Verify
cat("\nAll numeric now:\n")
sapply(X_num, class)

# X কে replace করুন
X <- X_num

library(xgboost)
library(ROSE)
library(caret)
library(pROC)

set.seed(42)

# Stratified 5-fold
folds <- createFolds(y, k = 5, list = TRUE, returnTrain = FALSE)

# Storage
all_probs    <- numeric(length(y))
all_preds    <- numeric(length(y))
fold_metrics <- data.frame(
  Fold        = 1:5,
  AUC_ROC     = NA,
  F1          = NA,
  Sensitivity = NA,
  Specificity = NA,
  Accuracy    = NA
)

for (i in 1:5) {
  cat("\n=== Fold", i, "===\n")
  
  test_idx  <- folds[[i]]
  train_idx <- setdiff(seq_along(y), test_idx)
  
  X_train <- X[train_idx, ]
  y_train <- y[train_idx]
  X_test  <- X[test_idx, ]
  y_test  <- y[test_idx]
  
  # ROSE শুধু training fold-এ
  train_df <- cbind(X_train, mentalsickness_exists = y_train)
  rose_out <- ROSE(
    mentalsickness_exists ~ .,
    data = train_df,
    p    = 0.35,
    seed = 42
  )$data
  
  X_rose <- rose_out[, names(X_train)]
  y_rose <- rose_out$mentalsickness_exists
  
  cat("  Train after ROSE: n =", nrow(X_rose),
      "| Pos rate =", round(mean(y_rose), 3), "\n")
  cat("  Test (original): n =", nrow(X_test),
      "| Pos rate =", round(mean(y_test), 3), "\n")
  
  # XGBoost
  dtrain <- xgb.DMatrix(data = as.matrix(X_rose), label = y_rose)
  dtest  <- xgb.DMatrix(data = as.matrix(X_test),  label = y_test)
  
  model <- xgb.train(
    params  = list(
      objective   = "binary:logistic",
      eval_metric = "logloss",
      max_depth   = 6,
      eta         = 0.05,
      subsample   = 0.8,
      seed        = 42
    ),
    data    = dtrain,
    nrounds = 200,
    verbose = 0
  )
  
  # Predict on original test fold
  probs <- predict(model, dtest)
  preds <- ifelse(probs >= 0.5, 1, 0)
  
  all_probs[test_idx] <- probs
  all_preds[test_idx] <- preds
  
  # Metrics
  tp <- sum(preds == 1 & y_test == 1)
  fp <- sum(preds == 1 & y_test == 0)
  fn <- sum(preds == 0 & y_test == 1)
  tn <- sum(preds == 0 & y_test == 0)
  
  precision <- ifelse((tp+fp)==0, 0, tp/(tp+fp))
  recall    <- ifelse((tp+fn)==0, 0, tp/(tp+fn))
  f1        <- ifelse((precision+recall)==0, 0,
                      2*precision*recall/(precision+recall))
  
  roc_obj <- roc(y_test, probs, quiet = TRUE)
  
  fold_metrics[i, "AUC_ROC"]     <- as.numeric(auc(roc_obj))
  fold_metrics[i, "F1"]          <- f1
  fold_metrics[i, "Sensitivity"] <- recall
  fold_metrics[i, "Specificity"] <- tn/(tn+fp)
  fold_metrics[i, "Accuracy"]    <- (tp+tn)/length(y_test)
  
  cat("  AUC =",  round(fold_metrics[i,"AUC_ROC"], 4),
      "| F1 =",   round(f1, 4),
      "| Sens =", round(recall, 4),
      "| Spec =", round(tn/(tn+fp), 4), "\n")
}

# Summary
cat("\n============================================================\n")
cat("PROPER CV RESULTS (ROSE inside folds)\n")
cat("============================================================\n")
cat(sprintf("AUC-ROC:     %.4f ± %.4f\n", mean(fold_metrics$AUC_ROC), sd(fold_metrics$AUC_ROC)))
cat(sprintf("F1-Score:    %.4f ± %.4f\n", mean(fold_metrics$F1),      sd(fold_metrics$F1)))
cat(sprintf("Sensitivity: %.4f ± %.4f\n", mean(fold_metrics$Sensitivity), sd(fold_metrics$Sensitivity)))
cat(sprintf("Specificity: %.4f ± %.4f\n", mean(fold_metrics$Specificity), sd(fold_metrics$Specificity)))
cat(sprintf("Accuracy:    %.4f ± %.4f\n", mean(fold_metrics$Accuracy),    sd(fold_metrics$Accuracy)))

# Confusion matrix
cat("\nAggregated Confusion Matrix:\n")
print(table(Predicted = all_preds, Actual = y))

# Save
write.csv(fold_metrics, "proper_cv_results.csv", row.names = FALSE)
cat("\nSaved: proper_cv_results.csv\n")

# Optimal threshold খুঁজুন
roc_all <- roc(y, all_probs, quiet = TRUE)
coords_df <- coords(roc_all, "best", best.method = "youden")
print(coords_df)

# Optimal threshold দিয়ে predictions
best_thresh <- coords_df$threshold

all_preds_opt <- ifelse(all_probs >= best_thresh, 1, 0)

# Confusion matrix
cm_opt <- table(Predicted = all_preds_opt, Actual = y)
print(cm_opt)

# Metrics
tp <- cm_opt[2,2]; fp <- cm_opt[2,1]
fn <- cm_opt[1,2]; tn <- cm_opt[1,1]

precision <- tp/(tp+fp)
recall    <- tp/(tp+fn)
f1        <- 2*precision*recall/(precision+recall)
spec      <- tn/(tn+fp)
acc       <- (tp+tn)/length(y)
auc_val   <- as.numeric(auc(roc_all))

cat("============================================================\n")
cat("FINAL RESULTS — Optimal Threshold:", round(best_thresh, 6), "\n")
cat("============================================================\n")
cat(sprintf("AUC-ROC:     %.4f\n", auc_val))
cat(sprintf("F1-Score:    %.4f\n", f1))
cat(sprintf("Sensitivity: %.4f\n", recall))
cat(sprintf("Specificity: %.4f\n", spec))
cat(sprintf("Accuracy:    %.4f\n", acc))
cat(sprintf("Precision:   %.4f\n", precision))
cat("\nConfusion Matrix:\n")
print(cm_opt)

# ============================================================
# Regenerate Fig1 (ROC Curves) and Fig5 (Confusion Matrix)
# Using corrected, leakage-free results
# Run this AFTER your proper CV loop has completed
# (requires: all_probs, all_preds, y, fold_metrics from your CV run)
# ============================================================

library(ggplot2)
library(pROC)
library(dplyr)

# ------------------------------------------------------------
# FIG 1 — ROC Curves for all 4 classifiers
# ------------------------------------------------------------
# NOTE: You need predicted probabilities for ALL FOUR models
# (XGBoost, Gradient Boosting, Random Forest, Logistic Regression)
# using the SAME proper CV scheme (ROSE inside folds only).
# Below assumes you have: all_probs_xgb, all_probs_gbm, all_probs_rf, all_probs_lr

roc_xgb <- roc(y, all_probs_xgb, quiet = TRUE)
roc_gbm <- roc(y, all_probs_gbm, quiet = TRUE)
roc_rf  <- roc(y, all_probs_rf,  quiet = TRUE)
roc_lr  <- roc(y, all_probs_lr,  quiet = TRUE)

auc_xgb <- round(as.numeric(auc(roc_xgb)), 4)
auc_gbm <- round(as.numeric(auc(roc_gbm)), 4)
auc_rf  <- round(as.numeric(auc(roc_rf)),  4)
auc_lr  <- round(as.numeric(auc(roc_lr)),  4)

# Combine into one data frame for ggplot
roc_df <- bind_rows(
  data.frame(fpr = 1 - roc_xgb$specificities, tpr = roc_xgb$sensitivities,
             Model = paste0("XGBoost (AUC=", auc_xgb, ")")),
  data.frame(fpr = 1 - roc_gbm$specificities, tpr = roc_gbm$sensitivities,
             Model = paste0("Gradient Boosting (AUC=", auc_gbm, ")")),
  data.frame(fpr = 1 - roc_rf$specificities,  tpr = roc_rf$sensitivities,
             Model = paste0("Random Forest (AUC=", auc_rf, ")")),
  data.frame(fpr = 1 - roc_lr$specificities,  tpr = roc_lr$sensitivities,
             Model = paste0("Logistic Regression (AUC=", auc_lr, ")"))
)

p1 <- ggplot(roc_df, aes(x = fpr, y = tpr, color = Model)) +
  geom_line(linewidth = 1.1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey60") +
  scale_x_continuous(labels = scales::percent, limits = c(0,1)) +
  scale_y_continuous(labels = scales::percent, limits = c(0,1)) +
  labs(
    title    = "ROC Curves — Youth Mental Illness Prediction",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold CV (ROSE applied within training folds only)",
    x = "False Positive Rate", y = "True Positive Rate"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.title = element_text(face = "bold")
  )

ggsave("Fig1_ROC_Curves_CORRECTED.png", p1, width = 10, height = 8, dpi = 300)


# ------------------------------------------------------------
# FIG 5 — Confusion Matrix (XGBoost, optimal threshold)
# ------------------------------------------------------------
# Using all_preds_opt (from optimal threshold) and y from your session

cm_table <- table(Predicted = all_preds_opt, Actual = y)

cm_df <- as.data.frame(cm_table)
cm_df$Predicted <- factor(cm_df$Predicted, levels = c(1, 0), labels = c("Yes", "No"))
cm_df$Actual    <- factor(cm_df$Actual,    levels = c(0, 1), labels = c("No", "Yes"))

p2 <- ggplot(cm_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1.5) +
  geom_text(aes(label = format(Freq, big.mark = ",")),
            color = "white", fontface = "bold", size = 10) +
  scale_fill_gradient(low = "#90CAF9", high = "#1A237E") +
  labs(
    title    = "Confusion Matrix — XGBoost (Best Model)",
    subtitle = "Youth Mental Illness Prediction | NCLS 2022 Bangladesh | Youden-optimal threshold = 0.0045"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold"),
    panel.grid = element_blank()
  )

ggsave("Fig5_Confusion_Matrix_CORRECTED.png", p2, width = 8, height = 7, dpi = 300)

cat("Saved: Fig1_ROC_Curves_CORRECTED.png\n")
cat("Saved: Fig5_Confusion_Matrix_CORRECTED.png\n")


# RData load করুন (যদি আগে না করা থাকে)
load("mental_health_neet_models.RData")
ls()

# এখন check করুন কোন object-এ proper-CV (GBM/RF/LR) results আছে কিনা
# আগের object গুলো ছিল: df_imp, model_gbm, model_lr, model_rf, model_xgb, results, shp
# এগুলো কি পুরনো (leaked) মডেল, নাকি নতুন run থেকে?

# Check করুন model_gbm কবে তৈরি হয়েছে / কী structure
str(model_gbm)
class(model_gbm)

# ============================================================
# Generate CORRECTED Fig1 (XGBoost ROC only) and Fig5 (Confusion Matrix)
# Using leakage-free results already computed
# ============================================================

library(ggplot2)
library(pROC)
library(scales)

# ------------------------------------------------------------
# You already have these objects in your R session from before:
#   all_probs   (XGBoost predicted probabilities, proper CV)
#   y           (true labels, 0/1)
#   best_thresh (Youden-optimal threshold = 0.004525)
#   all_preds_opt (predictions at optimal threshold)
# If not in memory, reload:
# fold_metrics <- read.csv("proper_cv_results.csv")
# ------------------------------------------------------------

# ============================================================
# FIG 1 — ROC Curve (XGBoost only, corrected)
# ============================================================

roc_xgb <- roc(y, all_probs, quiet = TRUE)
auc_xgb <- round(as.numeric(auc(roc_xgb)), 4)

roc_df <- data.frame(
  fpr = 1 - roc_xgb$specificities,
  tpr = roc_xgb$sensitivities
)

p1 <- ggplot(roc_df, aes(x = fpr, y = tpr)) +
  geom_line(color = "#D55E00", linewidth = 1.3) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey60") +
  scale_x_continuous(labels = percent, limits = c(0,1)) +
  scale_y_continuous(labels = percent, limits = c(0,1)) +
  annotate("text", x = 0.65, y = 0.15,
           label = paste0("XGBoost (AUC = ", auc_xgb, ")"),
           size = 5, fontface = "bold", color = "#D55E00") +
  labs(
    title    = "ROC Curve — Youth Mental Illness Prediction (XGBoost)",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold CV, ROSE applied within training folds only",
    x = "False Positive Rate", y = "True Positive Rate"
  ) +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"))

ggsave("Fig1_ROC_Curves_CORRECTED.png", p1, width = 9, height = 7, dpi = 300)
cat("Saved: Fig1_ROC_Curves_CORRECTED.png\n")


# ============================================================
# FIG 5 — Confusion Matrix (XGBoost, Youden-optimal threshold)
# ============================================================

cm_table <- table(Predicted = all_preds_opt, Actual = y)
cm_df <- as.data.frame(cm_table)
cm_df$Predicted <- factor(cm_df$Predicted, levels = c(1, 0), labels = c("Yes", "No"))
cm_df$Actual    <- factor(cm_df$Actual,    levels = c(0, 1), labels = c("No", "Yes"))

p2 <- ggplot(cm_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1.5) +
  geom_text(aes(label = format(Freq, big.mark = ",")),
            color = "white", fontface = "bold", size = 10) +
  scale_fill_gradient(low = "#90CAF9", high = "#1A237E") +
  labs(
    title    = "Confusion Matrix — XGBoost (Best Model)",
    subtitle = paste0("Youth Mental Illness Prediction | NCLS 2022 Bangladesh | ",
                      "Youden-optimal threshold = ", round(best_thresh, 4))
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold"),
    panel.grid = element_blank()
  )

ggsave("Fig5_Confusion_Matrix_CORRECTED.png", p2, width = 8, height = 7, dpi = 300)
cat("Saved: Fig5_Confusion_Matrix_CORRECTED.png\n")

# Step 1: Check করুন কী আছে এখন
ls()
# ============================================================
# COMPLETE SCRIPT — Run this all at once
# Rebuilds data, runs proper CV (ROSE inside folds), 
# finds optimal threshold, generates Fig1 and Fig5
# ============================================================

library(xgboost)
library(ROSE)
library(caret)
library(pROC)
library(ggplot2)
library(scales)

set.seed(42)

# ------------------------------------------------------------
# STEP 1: Load RData and rebuild X, y
# ------------------------------------------------------------
load("mental_health_neet_models.RData")

outcome  <- "mentalsickness_exists"
features <- setdiff(names(df_imp), outcome)

X <- df_imp[, features]
y <- df_imp[[outcome]]
y <- ifelse(y == "Yes", 1, 0)

cat("Total observations:", nrow(df_imp), "\n")
cat("Positive rate:", round(mean(y), 4), "\n")

# Convert any character/factor columns to numeric
for (col in names(X)) {
  if (is.character(X[[col]]) | is.factor(X[[col]])) {
    X[[col]] <- as.numeric(as.factor(X[[col]]))
  }
}

# ------------------------------------------------------------
# STEP 2: Proper 5-fold CV with ROSE inside training folds only
# ------------------------------------------------------------
folds <- createFolds(y, k = 5, list = TRUE, returnTrain = FALSE)

all_probs <- numeric(length(y))
all_preds <- numeric(length(y))

for (i in 1:5) {
  cat("\n=== Fold", i, "===\n")
  
  test_idx  <- folds[[i]]
  train_idx <- setdiff(seq_along(y), test_idx)
  
  X_train <- X[train_idx, ]
  y_train <- y[train_idx]
  X_test  <- X[test_idx, ]
  y_test  <- y[test_idx]
  
  # ROSE only on training fold
  train_df <- cbind(X_train, mentalsickness_exists = y_train)
  rose_out <- ROSE(
    mentalsickness_exists ~ .,
    data = train_df,
    p    = 0.35,
    seed = 42
  )$data
  
  X_rose <- rose_out[, names(X_train)]
  y_rose <- rose_out$mentalsickness_exists
  
  cat("  Train after ROSE: n =", nrow(X_rose),
      "| Pos rate =", round(mean(y_rose), 3), "\n")
  
  dtrain <- xgb.DMatrix(data = as.matrix(X_rose), label = y_rose)
  dtest  <- xgb.DMatrix(data = as.matrix(X_test),  label = y_test)
  
  model <- xgb.train(
    params = list(
      objective   = "binary:logistic",
      eval_metric = "logloss",
      max_depth   = 6,
      eta         = 0.05,
      subsample   = 0.8,
      seed        = 42
    ),
    data    = dtrain,
    nrounds = 200,
    verbose = 0
  )
  
  probs <- predict(model, dtest)
  all_probs[test_idx] <- probs
}

# ------------------------------------------------------------
# STEP 3: Find Youden-optimal threshold
# ------------------------------------------------------------
roc_all <- roc(y, all_probs, quiet = TRUE)
coords_df  <- coords(roc_all, "best", best.method = "youden")
best_thresh <- coords_df$threshold

cat("\nOptimal threshold:", round(best_thresh, 6), "\n")
cat("AUC:", round(as.numeric(auc(roc_all)), 4), "\n")

all_preds_opt <- ifelse(all_probs >= best_thresh, 1, 0)

# ------------------------------------------------------------
# STEP 4: Generate Fig1 — ROC Curve (XGBoost only)
# ------------------------------------------------------------
auc_xgb <- round(as.numeric(auc(roc_all)), 4)

roc_df <- data.frame(
  fpr = 1 - roc_all$specificities,
  tpr = roc_all$sensitivities
)

p1 <- ggplot(roc_df, aes(x = fpr, y = tpr)) +
  geom_line(color = "#D55E00", linewidth = 1.3) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey60") +
  scale_x_continuous(labels = percent, limits = c(0,1)) +
  scale_y_continuous(labels = percent, limits = c(0,1)) +
  annotate("text", x = 0.65, y = 0.15,
           label = paste0("XGBoost (AUC = ", auc_xgb, ")"),
           size = 5, fontface = "bold", color = "#D55E00") +
  labs(
    title    = "ROC Curve — Youth Mental Illness Prediction (XGBoost)",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold CV, ROSE applied within training folds only",
    x = "False Positive Rate", y = "True Positive Rate"
  ) +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"))

ggsave("Fig1_ROC_Curves_CORRECTED.png", p1, width = 9, height = 7, dpi = 300)
cat("\nSaved: Fig1_ROC_Curves_CORRECTED.png\n")

# ------------------------------------------------------------
# STEP 5: Generate Fig5 — Confusion Matrix
# ------------------------------------------------------------
cm_table <- table(Predicted = all_preds_opt, Actual = y)
print(cm_table)

cm_df <- as.data.frame(cm_table)
cm_df$Predicted <- factor(cm_df$Predicted, levels = c(1, 0), labels = c("Yes", "No"))
cm_df$Actual    <- factor(cm_df$Actual,    levels = c(0, 1), labels = c("No", "Yes"))

p2 <- ggplot(cm_df, aes(x = Actual, y = Predicted, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1.5) +
  geom_text(aes(label = format(Freq, big.mark = ",")),
            color = "white", fontface = "bold", size = 10) +
  scale_fill_gradient(low = "#90CAF9", high = "#1A237E") +
  labs(
    title    = "Confusion Matrix — XGBoost (Best Model)",
    subtitle = paste0("Youth Mental Illness Prediction | NCLS 2022 Bangladesh | ",
                      "Youden-optimal threshold = ", round(best_thresh, 4))
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold"),
    panel.grid = element_blank()
  )

ggsave("Fig5_Confusion_Matrix_CORRECTED.png", p2, width = 8, height = 7, dpi = 300)
cat("Saved: Fig5_Confusion_Matrix_CORRECTED.png\n")

cat("\n============================================================\n")
cat("DONE. Both figures saved in working directory:\n")
cat(getwd(), "\n")
cat("============================================================\n")

# চেক করুন ফাইলটা আছে কিনা
file.exists("Fig5_Confusion_Matrix_CORRECTED.png")
list.files(pattern = "Fig5")

load("mental_health_neet_models.RData")
names(df_imp)[grepl("wgt|weight", names(df_imp), ignore.case = TRUE)]
names(df_imp)
list.files(pattern = "NCLS")
# পুরো computer-এ খুঁজুন (একটু সময় লাগতে পারে)
list.files(path = "C:/Users/hp", pattern = "NCLS.*csv", recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
file.exists("NCLS22_Microdata_FINAL_RAW.csv")
# ============================================================
# RECOVER wgt_final AND MERGE INTO df_imp
# Re-runs Steps 2-4 of original Ml.R to rebuild `df` (same row
# order as df_imp), then attaches wgt_final by position.
# ============================================================

library(tidyverse)

# ------------------------------------------------------------
# STEP A: Reload raw data and rebuild df exactly as in Ml.R
# ------------------------------------------------------------
DATA_PATH <- "NCLS22_Microdata_FINAL_RAW.csv"   # <-- adjust path if needed
df_full <- read.csv(DATA_PATH, encoding = "latin1", stringsAsFactors = FALSE)
cat(nrow(df_full), "rows loaded\n")

vars_keep <- c(
  "mentalsickness_exists", "neet",
  "age", "sex", "marital", "rel", "migrtn",
  "edu_broad", "educ_level", "training",
  "urb", "div",
  "hhsize", "hhgsize", "hh_emp_new_has", "cls_head",
  "edu_sex_head_all", "social_hou_21_security",
  "strategic_hou_24_hh", "affected_hh",
  "hou_01", "hou_04", "hou_05", "hou_07", "hou_09", "hou_11", "hou_12",
  "dis_seeing", "dis_hearing", "dis_walking",
  "dis_remembering", "dis_takecare", "dis_speaking", "dis_personalcare",
  "hch_01a", "hch_01b", "hch_01c", "hch_01d", "hch_01e",
  "hch_01f", "hch_01g", "hch_01h", "hch_01i", "hch_01j",
  "hch_01k", "hch_01l", "hch_01m", "hch_01n", "hch_01o", "hch_01p",
  "cl_notcl", "child_labour", "haz_cond",
  "violnce_wp_exists", "Injuries_exists",
  "pr_withdrawn_hou_20_school", "pr_covid19_hou_22_hh",
  "wgt_final"
)

vars_keep <- vars_keep[vars_keep %in% names(df_full)]
df <- df_full[, vars_keep]
df <- df[df$age >= 5 & df$age <= 29, ]

cat(sprintf("Sample: %d rows\n", nrow(df)))

# ------------------------------------------------------------
# STEP B: Load the saved models/data (contains df_imp)
# ------------------------------------------------------------
load("mental_health_neet_models.RData")

cat("\ndf (rebuilt) rows: ", nrow(df), "\n")
cat("df_imp (saved) rows:", nrow(df_imp), "\n")

# ------------------------------------------------------------
# STEP C: Sanity check — confirm row alignment before merging
# Compare 'age' column between rebuilt df and df_imp; they MUST
# match exactly in order, or the weight merge will be wrong.
# ------------------------------------------------------------
if (nrow(df) == nrow(df_imp)) {
  age_match <- all(df$age == df_imp$age)
  cat("\nRow count matches:", nrow(df) == nrow(df_imp), "\n")
  cat("Age columns identical (row-order check):", age_match, "\n")
  
  if (age_match) {
    cat("\n✅ SAFE TO MERGE — row order confirmed identical.\n")
    df_imp$wgt_final <- df$wgt_final
  } else {
    stop("❌ Age mismatch — row order differs. DO NOT merge blindly. ",
         "Check for any filtering step (e.g., complete.cases) that may ",
         "have dropped/reordered rows between df and df_imp.")
  }
} else {
  cat("\n⚠️ Row counts differ:\n")
  cat("  df (rebuilt):", nrow(df), "\n")
  cat("  df_imp (saved):", nrow(df_imp), "\n")
  cat("This likely means df_imp went through additional filtering\n")
  cat("(e.g., filter(!is.na(mentalsickness_exists))) not captured here.\n")
  cat("Re-run the ORIGINAL filtering steps from Ml.R lines ~690-700\n")
  cat("on `df` before merging, to match df_imp's row set exactly.\n")
}

# ------------------------------------------------------------
# STEP D: If merge succeeded, save updated df_imp with weights
# ------------------------------------------------------------
if ("wgt_final" %in% names(df_imp)) {
  cat("\nWeight summary in df_imp:\n")
  print(summary(df_imp$wgt_final))
  
  save(df_imp, model_gbm, model_lr, model_rf, model_xgb, results, shp,
       file = "mental_health_neet_models_WEIGHTED.RData")
  cat("\n✅ Saved: mental_health_neet_models_WEIGHTED.RData (df_imp now includes wgt_final)\n")
}

# ============================================================
# WEIGHTED ANALYSIS — using mental_health_neet_models_WEIGHTED.RData
# Step 1: Weighted prevalence (survey package)
# Step 2: XGBoost with sample weights, proper CV (ROSE in-fold)
# ============================================================

library(survey)
library(xgboost)
library(ROSE)
library(caret)
library(pROC)

set.seed(42)

# ------------------------------------------------------------
# STEP 0: Load weighted data
# ------------------------------------------------------------
load("mental_health_neet_models_WEIGHTED.RData")

outcome  <- "mentalsickness_exists"
w        <- df_imp$wgt_final
features <- setdiff(names(df_imp), c(outcome, "wgt_final"))

X <- df_imp[, features]
y <- df_imp[[outcome]]
y <- ifelse(y == "Yes", 1, 0)

for (col in names(X)) {
  if (is.character(X[[col]]) | is.factor(X[[col]])) {
    X[[col]] <- as.numeric(as.factor(X[[col]]))
  }
}

cat("n =", nrow(df_imp), "\n")
cat("Unweighted prevalence:", round(mean(y), 4), "\n")

# ============================================================
# STEP 1: WEIGHTED DESCRIPTIVE STATISTICS
# ============================================================
svy_data <- data.frame(X, mentalsickness_exists = y, wgt = w)
svy_design <- svydesign(ids = ~1, weights = ~wgt, data = svy_data)

weighted_prev <- svymean(~mentalsickness_exists, svy_design)
cat("\n============================================================\n")
cat("WEIGHTED vs UNWEIGHTED prevalence\n")
cat("============================================================\n")
cat("Unweighted prevalence:", round(mean(y), 4), "\n")
cat("Weighted prevalence:  ", round(coef(weighted_prev), 4),
    "(SE =", round(SE(weighted_prev), 4), ")\n")

ci <- confint(weighted_prev)
cat("Weighted 95% CI:      [", round(ci[1], 4), ",", round(ci[2], 4), "]\n")

# ============================================================
# STEP 2: XGBoost with sample weights, proper CV (ROSE in-fold)
# ============================================================
folds <- createFolds(y, k = 5, list = TRUE, returnTrain = FALSE)
all_probs_w <- numeric(length(y))

for (i in 1:5) {
  cat("\n=== Fold", i, "(weighted) ===\n")
  
  test_idx  <- folds[[i]]
  train_idx <- setdiff(seq_along(y), test_idx)
  
  X_train <- X[train_idx, ]
  y_train <- y[train_idx]
  w_train <- w[train_idx]
  X_test  <- X[test_idx, ]
  y_test  <- y[test_idx]
  
  train_df <- cbind(X_train, mentalsickness_exists = y_train)
  rose_out <- ROSE(
    mentalsickness_exists ~ .,
    data = train_df,
    p    = 0.35,
    seed = 42
  )$data
  
  X_rose <- rose_out[, names(X_train)]
  y_rose <- rose_out$mentalsickness_exists
  
  # Approximate weight for ROSE-balanced rows: mean of original training weights
  w_rose <- rep(mean(w_train), nrow(X_rose))
  
  dtrain <- xgb.DMatrix(data = as.matrix(X_rose), label = y_rose, weight = w_rose)
  dtest  <- xgb.DMatrix(data = as.matrix(X_test),  label = y_test)
  
  model <- xgb.train(
    params = list(
      objective   = "binary:logistic",
      eval_metric = "logloss",
      max_depth   = 6,
      eta         = 0.05,
      subsample   = 0.8,
      seed        = 42
    ),
    data    = dtrain,
    nrounds = 200,
    verbose = 0
  )
  
  probs <- predict(model, dtest)
  all_probs_w[test_idx] <- probs
}

# ------------------------------------------------------------
# STEP 3: Weighted evaluation
# ------------------------------------------------------------
roc_w <- roc(y, all_probs_w, quiet = TRUE)
cat("\n============================================================\n")
cat("WEIGHTED MODEL RESULTS\n")
cat("============================================================\n")
cat("AUC-ROC:", round(as.numeric(auc(roc_w)), 4), "\n")

coords_w <- coords(roc_w, "best", best.method = "youden")
best_thresh_w <- coords_w$threshold
cat("Optimal threshold:", round(best_thresh_w, 6), "\n")

all_preds_w <- ifelse(all_probs_w >= best_thresh_w, 1, 0)

tp_w <- sum(w[y == 1 & all_preds_w == 1])
fn_w <- sum(w[y == 1 & all_preds_w == 0])
fp_w <- sum(w[y == 0 & all_preds_w == 1])
tn_w <- sum(w[y == 0 & all_preds_w == 0])

sens_w <- tp_w / (tp_w + fn_w)
spec_w <- tn_w / (tn_w + fp_w)
prec_w <- tp_w / (tp_w + fp_w)
f1_w   <- 2 * prec_w * sens_w / (prec_w + sens_w)

cat("Weighted Sensitivity:", round(sens_w, 4), "\n")
cat("Weighted Specificity:", round(spec_w, 4), "\n")
cat("Weighted Precision:  ", round(prec_w, 4), "\n")
cat("Weighted F1:         ", round(f1_w, 4), "\n")

# ------------------------------------------------------------
# STEP 4: Unweighted confusion matrix (n, for comparison)
# ------------------------------------------------------------
cm_unweighted <- table(Predicted = all_preds_w, Actual = y)
cat("\nUnweighted (raw n) confusion matrix at this threshold:\n")
print(cm_unweighted)

# ------------------------------------------------------------
# STEP 5: Save
# ------------------------------------------------------------
write.csv(
  data.frame(
    metric = c("Weighted_Prevalence", "Weighted_Prevalence_CI_low", "Weighted_Prevalence_CI_high",
               "AUC", "Sensitivity", "Specificity", "Precision", "F1", "Threshold"),
    value = c(round(coef(weighted_prev),4), round(ci[1],4), round(ci[2],4),
              round(as.numeric(auc(roc_w)),4), round(sens_w,4),
              round(spec_w,4), round(prec_w,4), round(f1_w,4),
              round(best_thresh_w,6))
  ),
  "weighted_results_final.csv", row.names = FALSE
)
cat("\n✅ Saved: weighted_results_final.csv\n")

cat("Unweighted prevalence:", round(mean(y), 4), "\n")
cat("Weighted prevalence:  ", round(coef(weighted_prev), 4), "\n")
ci <- confint(weighted_prev)
cat("Weighted 95% CI: [", round(ci[1],4), ",", round(ci[2],4), "]\n")
load("mental_health_neet_models_WEIGHTED.RData")
cat("Division variable values:\n")
print(table(df_imp$div))


# ============================================================
# GEOGRAPHIC HOLDOUT VALIDATION
# Partial external validation: train on some divisions, 
# test on held-out divisions never seen during training
# ============================================================

library(xgboost)
library(ROSE)
library(pROC)

set.seed(42)

# ------------------------------------------------------------
# STEP 0: Load data
# ------------------------------------------------------------
load("mental_health_neet_models_WEIGHTED.RData")

outcome  <- "mentalsickness_exists"
features <- setdiff(names(df_imp), c(outcome, "wgt_final"))

X <- df_imp[, features]
y <- df_imp[[outcome]]
y <- ifelse(y == "Yes", 1, 0)

# Check division variable name/values
cat("Division variable values:\n")
print(table(df_imp$div))

for (col in names(X)) {
  if (is.character(X[[col]]) | is.factor(X[[col]])) {
    X[[col]] <- as.numeric(as.factor(X[[col]]))
  }
}

# ------------------------------------------------------------
# STEP 1: Define geographic holdout split
# Bangladesh has 8 divisions. We hold out 2-3 divisions entirely
# as a "pseudo-external" test set never seen during training.
# ------------------------------------------------------------
div_raw <- df_imp$div   # original (pre-numeric-conversion) division labels
cat("\nUnique divisions:\n")
print(unique(div_raw))

# ADJUST these division codes/names to match what you see above.
# Example: hold out Sylhet and Barisal as "external" test divisions
holdout_divisions <- c(35, 55)  # smallest two divisions held out as pseudo-external test set

test_idx  <- which(div_raw %in% holdout_divisions)
train_idx <- which(!(div_raw %in% holdout_divisions))

cat("\nTrain set (other divisions): n =", length(train_idx), "\n")
cat("Test set (held-out divisions):  n =", length(test_idx), "\n")
cat("Held-out divisions:", paste(holdout_divisions, collapse=", "), "\n")

if (length(test_idx) == 0) {
  stop("No rows matched holdout_divisions — check the exact labels printed above ",
       "and update holdout_divisions accordingly.")
}

X_train <- X[train_idx, ]
y_train <- y[train_idx]
X_test  <- X[test_idx, ]
y_test  <- y[test_idx]

cat("\nTrain positive rate:", round(mean(y_train), 4), "\n")
cat("Test positive rate: ", round(mean(y_test), 4), "\n")

# ------------------------------------------------------------
# STEP 2: ROSE on training data only (geographic train set)
# ------------------------------------------------------------
train_df <- cbind(X_train, mentalsickness_exists = y_train)
rose_out <- ROSE(
  mentalsickness_exists ~ .,
  data = train_df,
  p    = 0.35,
  seed = 42
)$data

X_rose <- rose_out[, names(X_train)]
y_rose <- rose_out$mentalsickness_exists

cat("\nTraining set after ROSE: n =", nrow(X_rose),
    "| Pos rate =", round(mean(y_rose), 3), "\n")

# ------------------------------------------------------------
# STEP 3: Train XGBoost on non-holdout divisions
# ------------------------------------------------------------
dtrain <- xgb.DMatrix(data = as.matrix(X_rose), label = y_rose)
dtest  <- xgb.DMatrix(data = as.matrix(X_test),  label = y_test)

model_geo <- xgb.train(
  params = list(
    objective   = "binary:logistic",
    eval_metric = "logloss",
    max_depth   = 6,
    eta         = 0.05,
    subsample   = 0.8,
    seed        = 42
  ),
  data    = dtrain,
  nrounds = 200,
  verbose = 0
)

# ------------------------------------------------------------
# STEP 4: Evaluate on held-out divisions (never seen in training)
# ------------------------------------------------------------
probs_geo <- predict(model_geo, dtest)
roc_geo <- roc(y_test, probs_geo, quiet = TRUE)

auc_geo <- as.numeric(auc(roc_geo))
cat("\n============================================================\n")
cat("GEOGRAPHIC HOLDOUT VALIDATION RESULTS\n")
cat("============================================================\n")
cat("AUC-ROC (held-out divisions):", round(auc_geo, 4), "\n")

coords_geo <- coords(roc_geo, "best", best.method = "youden")
thresh_geo <- coords_geo$threshold
preds_geo <- ifelse(probs_geo >= thresh_geo, 1, 0)

tp <- sum(preds_geo == 1 & y_test == 1)
fp <- sum(preds_geo == 1 & y_test == 0)
fn <- sum(preds_geo == 0 & y_test == 1)
tn <- sum(preds_geo == 0 & y_test == 0)

sens_geo <- tp / (tp + fn)
spec_geo <- tn / (tn + fp)
prec_geo <- tp / (tp + fp)
f1_geo   <- 2 * prec_geo * sens_geo / (prec_geo + sens_geo)

cat("Optimal threshold:", round(thresh_geo, 6), "\n")
cat("Sensitivity:", round(sens_geo, 4), "\n")
cat("Specificity:", round(spec_geo, 4), "\n")
cat("Precision:  ", round(prec_geo, 4), "\n")
cat("F1:         ", round(f1_geo, 4), "\n")

cat("\nConfusion matrix (held-out divisions):\n")
print(table(Predicted = preds_geo, Actual = y_test))

# ------------------------------------------------------------
# STEP 5: Compare to main (random 5-fold CV) results
# ------------------------------------------------------------
cat("\n============================================================\n")
cat("COMPARISON: Random CV (main analysis) vs Geographic Holdout\n")
cat("============================================================\n")
cat("Random 5-fold CV AUC:      0.9227\n")
cat("Geographic holdout AUC:   ", round(auc_geo, 4), "\n")
cat("Difference:               ", round(0.9227 - auc_geo, 4), "\n")

# ------------------------------------------------------------
# STEP 6: Save
# ------------------------------------------------------------
write.csv(
  data.frame(
    metric = c("AUC", "Sensitivity", "Specificity", "Precision", "F1", "Threshold",
               "Train_n", "Test_n", "Holdout_divisions"),
    value = c(round(auc_geo,4), round(sens_geo,4), round(spec_geo,4),
              round(prec_geo,4), round(f1_geo,4), round(thresh_geo,6),
              length(train_idx), length(test_idx),
              paste(holdout_divisions, collapse="; "))
  ),
  "geographic_holdout_results.csv", row.names = FALSE
)
cat("\n✅ Saved: geographic_holdout_results.csv\n")