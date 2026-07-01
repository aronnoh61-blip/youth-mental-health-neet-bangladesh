# ── STEP 1: Install & Load Packages ─────────────────────────
# Run this first — may take 2-3 minutes first time

packages <- c("tidyverse", "caret", "randomForest", "gbm", "xgboost",
              "lightgbm", "pROC", "ROSE", "mice", "vip",
              "shapviz", "ggplot2", "ggpubr", "flextable",
              "officer", "scales", "corrplot", "tableone")

install_if_missing <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE, repos = "https://cloud.r-project.org")
  }
}

invisible(lapply(packages, install_if_missing))
invisible(lapply(packages, library, character.only = TRUE))

cat("✅ STEP 1 complete — all packages loaded\n")

# ── STEP 2: Load Data ────────────────────────────────────────
# Change this path to where your CSV file is located
DATA_PATH <- file.choose()
df_full <- read.csv(DATA_PATH, encoding = "latin1", stringsAsFactors = FALSE)
cat(nrow(df_full), "rows loaded\n")
# STEP 3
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
cat(sprintf("Mental illness: %d cases (%.2f%%)\n",
            sum(df$mentalsickness_exists == 1, na.rm=TRUE),
            mean(df$mentalsickness_exists == 1, na.rm=TRUE) * 100))

# STEP 4 — Feature Engineering
dis_cols <- c("dis_seeing", "dis_hearing", "dis_walking",
              "dis_remembering", "dis_takecare", "dis_speaking", "dis_personalcare")
dis_cols <- dis_cols[dis_cols %in% names(df)]

df$disability_score <- rowSums(
  sapply(df[, dis_cols], function(x) as.numeric(as.numeric(x) > 1)),
  na.rm = TRUE
)
df$any_disability <- as.integer(df$disability_score > 0)

hch_cols <- grep("^hch_", names(df), value = TRUE)
df$hh_health_burden <- rowSums(
  sapply(df[, hch_cols], function(x) as.numeric(x == 1)),
  na.rm = TRUE
)

df$any_injury_violence <- as.integer(
  (df$violnce_wp_exists > 0) | (df$Injuries_exists > 0)
)

cat_vars <- c("sex", "urb", "div", "marital", "edu_broad", "rel",
              "cls_head", "cl_notcl", "child_labour")
for (v in cat_vars) {
  if (v %in% names(df)) df[[v]] <- as.factor(df[[v]])
}

df$mentalsickness_exists <- factor(
  df$mentalsickness_exists,
  levels = c(0, 1),
  labels = c("No", "Yes")
)

cat("✅ Step 4 done\n")
cat(sprintf("disability_score range: %d - %d\n",
            min(df$disability_score, na.rm=TRUE),
            max(df$disability_score, na.rm=TRUE)))
cat(sprintf("hh_health_burden range: %d - %d\n",
            min(df$hh_health_burden, na.rm=TRUE),
            max(df$hh_health_burden, na.rm=TRUE)))

# STEP 5 — MICE Imputation
library(mice)

FEATURES <- c(
  "age", "sex", "edu_broad", "educ_level", "marital", "migrtn", "training", "rel",
  "urb", "div", "hhsize", "hhgsize", "hh_emp_new_has", "cls_head",
  "edu_sex_head_all", "social_hou_21_security", "strategic_hou_24_hh",
  "affected_hh", "hou_01", "hou_04", "hou_05", "hou_07", "hou_09", "hou_11", "hou_12",
  "disability_score", "any_disability", "hh_health_burden", "any_injury_violence",
  "cl_notcl", "pr_withdrawn_hou_20_school", "pr_covid19_hou_22_hh"
)
FEATURES <- FEATURES[FEATURES %in% names(df)]

df_model <- df[, c(FEATURES, "mentalsickness_exists")]

cat("Missing values before imputation:\n")
missing_pct <- round(colMeans(is.na(df_model)) * 100, 1)
print(missing_pct[missing_pct > 0])

cat("\nRunning MICE (3-5 minutes)...\n")
mice_out <- mice(df_model, m = 1, method = "pmm",
                 maxit = 5, seed = 42, printFlag = TRUE)
df_imp <- complete(mice_out, 1)
df_imp$mentalsickness_exists <- df_model$mentalsickness_exists

cat(sprintf("\n✅ Step 5 done — Missing after imputation: %d\n",
            sum(is.na(df_imp[, FEATURES]))))

# STEP 6 — Class Imbalance Fix (ROSE)
library(ROSE)

set.seed(42)
df_bal <- ROSE(mentalsickness_exists ~ ., 
               data = df_imp, 
               seed = 42, 
               p = 0.35)$data

cat("✅ Step 6 done\n")
cat("Class distribution after balancing:\n")
print(table(df_bal$mentalsickness_exists))
cat(sprintf("Total rows: %d\n", nrow(df_bal)))

# STEP 7 — Train/Test Split
library(caret)

set.seed(42)
train_idx <- createDataPartition(df_bal$mentalsickness_exists,
                                 p = 0.75, list = FALSE)
train_data <- df_bal[train_idx, ]
test_data  <- df_bal[-train_idx, ]

ctrl <- trainControl(
  method          = "cv",
  number          = 5,
  classProbs      = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final",
  verboseIter     = TRUE
)

cat("✅ Step 7 done\n")
cat(sprintf("Train: %d rows | Test: %d rows\n",
            nrow(train_data), nrow(test_data)))
cat("Class distribution in train:\n")
print(table(train_data$mentalsickness_exists))

# STEP 8a — Logistic Regression (দ্রুত, ~1 মিনিট)
library(caret)

set.seed(42)
model_lr <- train(
  mentalsickness_exists ~ .,
  data      = train_data,
  method    = "glm",
  family    = "binomial",
  trControl = ctrl,
  metric    = "ROC"
)

cat("✅ Logistic Regression done\n")
cat(sprintf("CV AUC: %.4f\n", max(model_lr$results$ROC)))

# STEP 8b — Random Forest (~5-10 মিনিট)
set.seed(42)
model_rf <- train(
  mentalsickness_exists ~ .,
  data      = train_data,
  method    = "rf",
  ntree     = 300,
  trControl = ctrl,
  metric    = "ROC",
  tuneGrid  = expand.grid(mtry = c(3, 5, 7))
)

cat("✅ Random Forest done\n")
cat(sprintf("CV AUC: %.4f\n", max(model_rf$results$ROC))) 

# STEP 8c — XGBoost (সরাসরি, caret ছাড়া)
library(xgboost)

# Data matrix তৈরি
x_train <- model.matrix(mentalsickness_exists ~ . - 1, data = train_data)
x_test  <- model.matrix(mentalsickness_exists ~ . - 1, data = test_data)
y_train <- as.integer(train_data$mentalsickness_exists == "Yes")
y_test  <- as.integer(test_data$mentalsickness_exists == "Yes")

dtrain <- xgb.DMatrix(data = x_train, label = y_train)
dtest  <- xgb.DMatrix(data = x_test,  label = y_test)

set.seed(42)
model_xgb <- xgb.train(
  params = list(
    objective        = "binary:logistic",
    eval_metric      = "auc",
    max_depth        = 6,
    eta              = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8
  ),
  data    = dtrain,
  nrounds = 200,
  watchlist = list(train = dtrain, test = dtest),
  verbose = 0
)

# AUC দেখুন
xgb_probs <- predict(model_xgb, dtest)
library(pROC)
xgb_auc <- auc(roc(y_test, xgb_probs, quiet = TRUE))
cat(sprintf("✅ XGBoost done — Test AUC: %.4f\n", xgb_auc))
# STEP 8d — Gradient Boosting (~5-10 মিনিট)
set.seed(42)
model_gbm <- train(
  mentalsickness_exists ~ .,
  data      = train_data,
  method    = "gbm",
  trControl = ctrl,
  metric    = "ROC",
  verbose   = FALSE,
  tuneGrid  = expand.grid(
    n.trees           = c(100, 200),
    interaction.depth = c(3, 5),
    shrinkage         = c(0.05, 0.1),
    n.minobsinnode    = 10
  )
)

cat("✅ Gradient Boosting done\n")
cat(sprintf("CV AUC: %.4f\n", max(model_gbm$results$ROC)))

# STEP 9 — Test Set Evaluation
library(pROC)

# LR evaluate
lr_probs <- predict(model_lr, test_data, type = "prob")[, "Yes"]
lr_preds <- predict(model_lr, test_data)
lr_cm    <- confusionMatrix(lr_preds, test_data$mentalsickness_exists, positive = "Yes")

# RF evaluate
rf_probs <- predict(model_rf, test_data, type = "prob")[, "Yes"]
rf_preds <- predict(model_rf, test_data)
rf_cm    <- confusionMatrix(rf_preds, test_data$mentalsickness_exists, positive = "Yes")

# GBM evaluate
gbm_probs <- predict(model_gbm, test_data, type = "prob")[, "Yes"]
gbm_preds <- predict(model_gbm, test_data)
gbm_cm    <- confusionMatrix(gbm_preds, test_data$mentalsickness_exists, positive = "Yes")

# XGBoost (আলাদাভাবে train হয়েছে)
y_test_bin <- as.integer(test_data$mentalsickness_exists == "Yes")

results <- data.frame(
  Model       = c("Logistic Regression", "Random Forest", 
                  "XGBoost", "Gradient Boosting"),
  AUC_ROC     = round(c(
    as.numeric(auc(roc(test_data$mentalsickness_exists, lr_probs,  quiet=TRUE))),
    as.numeric(auc(roc(test_data$mentalsickness_exists, rf_probs,  quiet=TRUE))),
    as.numeric(xgb_auc),
    as.numeric(auc(roc(test_data$mentalsickness_exists, gbm_probs, quiet=TRUE)))
  ), 4),
  F1          = round(c(
    lr_cm$byClass["F1"],  rf_cm$byClass["F1"],
    NA,                   gbm_cm$byClass["F1"]
  ), 4),
  Sensitivity = round(c(
    lr_cm$byClass["Sensitivity"],  rf_cm$byClass["Sensitivity"],
    NA,                            gbm_cm$byClass["Sensitivity"]
  ), 4),
  Specificity = round(c(
    lr_cm$byClass["Specificity"],  rf_cm$byClass["Specificity"],
    NA,                            gbm_cm$byClass["Specificity"]
  ), 4),
  Accuracy    = round(c(
    lr_cm$overall["Accuracy"],  rf_cm$overall["Accuracy"],
    NA,                         gbm_cm$overall["Accuracy"]
  ), 4)
)

cat("✅ Step 9 done — Model Performance:\n")
print(results)
cat(sprintf("\n🏆 Best model: %s (AUC = %.4f)\n",
            results$Model[which.max(results$AUC_ROC)],
            max(results$AUC_ROC)))

# STEP 10 — ROC Curves Figure
library(ggplot2)

# সব ROC object তৈরি
roc_lr  <- roc(test_data$mentalsickness_exists, lr_probs,  quiet=TRUE)
roc_rf  <- roc(test_data$mentalsickness_exists, rf_probs,  quiet=TRUE)
roc_xgb <- roc(y_test_bin, xgb_probs,                     quiet=TRUE)
roc_gbm <- roc(test_data$mentalsickness_exists, gbm_probs, quiet=TRUE)

# ROC data frame তৈরি
roc_df <- bind_rows(
  data.frame(FPR=1-roc_lr$specificities,  TPR=roc_lr$sensitivities,
             Model=sprintf("Logistic Regression (AUC=%.4f)", auc(roc_lr))),
  data.frame(FPR=1-roc_rf$specificities,  TPR=roc_rf$sensitivities,
             Model=sprintf("Random Forest (AUC=%.4f)",       auc(roc_rf))),
  data.frame(FPR=1-roc_xgb$specificities, TPR=roc_xgb$sensitivities,
             Model=sprintf("XGBoost (AUC=%.4f)",             auc(roc_xgb))),
  data.frame(FPR=1-roc_gbm$specificities, TPR=roc_gbm$sensitivities,
             Model=sprintf("Gradient Boosting (AUC=%.4f)",   auc(roc_gbm)))
)

p_roc <- ggplot(roc_df, aes(x=FPR, y=TPR, color=Model)) +
  geom_line(linewidth=1.8) +
  geom_abline(slope=1, intercept=0, linetype="dashed", color="#9CA3AF") +
  scale_color_manual(values=c("#2563EB","#16A34A","#D97706","#DC2626")) +
  scale_x_continuous(labels=scales::percent) +
  scale_y_continuous(labels=scales::percent) +
  labs(
    title    = "ROC Curves — Youth Mental Illness Prediction",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold Cross-Validation",
    x        = "False Positive Rate",
    y        = "True Positive Rate",
    color    = NULL
  ) +
  theme_minimal(base_size=13) +
  theme(
    plot.title      = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle   = element_text(color="#555555"),
    legend.position = "bottom",
    legend.text     = element_text(size=9),
    panel.grid.minor = element_blank()
  )

ggsave("Fig1_ROC_Curves.png", p_roc, width=9, height=7, dpi=200, bg="white")
cat("✅ Step 10 done — Fig1_ROC_Curves.png saved\n")


# STEP 11 — Variable Importance Figure
install.packages("Ckmeans.1d.dp")
library(Ckmeans.1d.dp)

library(vip)

# Random Forest importance
p_vip_rf <- vip(model_rf, num_features=15,
                aesthetics=list(fill="#16A34A", alpha=0.85)) +
  labs(
    title    = "Variable Importance — Random Forest",
    subtitle = "Top 15 Predictors of Youth Mental Illness | NCLS 2022",
    x        = "Importance",
    y        = NULL
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title      = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle   = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig2a_VIP_RandomForest.png", p_vip_rf,
       width=10, height=7, dpi=200, bg="white")

# Gradient Boosting importance
p_vip_gbm <- vip(model_gbm, num_features=15,
                 aesthetics=list(fill="#D97706", alpha=0.85)) +
  labs(
    title    = "Variable Importance — Gradient Boosting",
    subtitle = "Top 15 Predictors of Youth Mental Illness | NCLS 2022",
    x        = "Importance",
    y        = NULL
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title      = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle   = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig2b_VIP_GradientBoosting.png", p_vip_gbm,
       width=10, height=7, dpi=200, bg="white")

# XGBoost importance
xgb_imp <- xgb.importance(model = model_xgb)
p_vip_xgb <- xgb.ggplot.importance(xgb_imp, top_n=15) +
  labs(
    title    = "Variable Importance — XGBoost",
    subtitle = "Top 15 Predictors of Youth Mental Illness | NCLS 2022"
  ) +
  scale_fill_manual(values=rep("#D97706", 15), guide="none") +
  theme_minimal(base_size=12) +
  theme(
    plot.title      = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle   = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig2c_VIP_XGBoost.png", p_vip_xgb,
       width=10, height=7, dpi=200, bg="white")

cat("✅ Step 11 done — Fig2a, Fig2b, Fig2c saved\n")

# STEP 12 — Mental Illness by Subgroup
subgroup_stats <- data.frame(
  Subgroup = c("Female", "Male", "Rural", "Urban",
               "NEET", "Non-NEET",
               "Has Disability", "No Disability",
               "Child Labour", "No Child Labour"),
  Rate = c(
    mean(df_imp$mentalsickness_exists[df_imp$sex==2]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$sex==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$urb==2]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$urb==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$mentalsickness_exists) & 
                                        df_imp$neet==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$mentalsickness_exists) & 
                                        df_imp$neet==0]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$any_disability==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$any_disability==0]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$cl_notcl) & 
                                        df_imp$cl_notcl==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$cl_notcl) & 
                                        df_imp$cl_notcl==2]=="Yes", na.rm=TRUE) * 100
  )
)

overall_rate <- mean(df_imp$mentalsickness_exists=="Yes", na.rm=TRUE) * 100

p_subgroup <- ggplot(subgroup_stats, 
                     aes(x=reorder(Subgroup, Rate), y=Rate,
                         fill=Rate > overall_rate)) +
  geom_col(alpha=0.85, width=0.7) +
  geom_text(aes(label=sprintf("%.1f%%", Rate)),
            hjust=-0.15, size=3.8, fontface="bold") +
  geom_vline(xintercept=0, color="#9CA3AF", linetype="dashed", linewidth=0.8) +
  scale_fill_manual(values=c("#2563EB","#DC2626"), guide="none") +
  scale_y_continuous(
    limits=c(0, max(subgroup_stats$Rate) * 1.25),
    labels=function(x) paste0(x, "%")
  ) +
  coord_flip() +
  labs(
    title    = "Mental Illness Prevalence by Subgroup",
    subtitle = sprintf("NCLS 2022 Bangladesh | Overall rate = %.1f%%", overall_rate),
    x        = NULL,
    y        = "Prevalence (%)"
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle    = element_text(color="#555555"),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank()
  )

ggsave("Fig3_Subgroup_Prevalence.png", p_subgroup,
       width=10, height=7, dpi=200, bg="white")
cat("✅ Step 12 done — Fig3_Subgroup_Prevalence.png saved\n")

# STEP 13 — Age x Sex Mental Illness Trajectory
age_sex_mental <- df_imp %>%
  mutate(
    mental    = as.integer(mentalsickness_exists == "Yes"),
    sex_label = case_when(
      sex == 1 ~ "Male",
      sex == 2 ~ "Female",
      TRUE     ~ NA_character_
    )
  ) %>%
  filter(!is.na(sex_label), age >= 5, age <= 29) %>%
  group_by(age, sex_label) %>%
  summarise(
    rate = mean(mental, na.rm=TRUE) * 100,
    n    = n(),
    .groups = "drop"
  )

p_age <- ggplot(age_sex_mental, aes(x=age, y=rate, color=sex_label)) +
  geom_line(linewidth=2) +
  geom_point(size=3) +
  scale_color_manual(values=c("Female"="#DC2626", "Male"="#2563EB")) +
  scale_x_continuous(breaks=seq(5, 29, by=2)) +
  scale_y_continuous(labels=function(x) paste0(x, "%")) +
  labs(
    title    = "Mental Illness Rate by Age and Sex",
    subtitle = "NCLS 2022 Bangladesh | Youth aged 5–29",
    x        = "Age",
    y        = "Prevalence (%)",
    color    = NULL
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle    = element_text(color="#555555"),
    legend.position  = "top",
    panel.grid.minor = element_blank()
  )

ggsave("Fig4_Age_Sex_Trajectory.png", p_age,
       width=10, height=6, dpi=200, bg="white")
cat("✅ Step 13 done — Fig4_Age_Sex_Trajectory.png saved\n")

getwd()
shell.exec(getwd())
# Fix 1: neet variable check করুন
table(df_imp$neet, useNA="always")

# Fix 2: age 18+ এ কতজন আছে
table(df_imp$age >= 18, df_imp$sex, useNA="always")


# Fix 1: neet original df থেকে নিন
df_imp$neet <- df$neet[1:nrow(df_imp)]

# Check
cat("NEET distribution:\n")
table(df_imp$neet, useNA="always")

# Fix 2: Age trajectory শুধু 5-17 পর্যন্ত দেখান (data আছে এই range-এ)
age_sex_mental <- df_imp %>%
  mutate(
    mental    = as.integer(mentalsickness_exists == "Yes"),
    sex_label = case_when(
      sex == 1 ~ "Male",
      sex == 2 ~ "Female",
      TRUE     ~ NA_character_
    )
  ) %>%
  filter(!is.na(sex_label), age >= 5, age <= 17) %>%  # 5-17 তে limit
  group_by(age, sex_label) %>%
  summarise(
    rate = mean(mental, na.rm=TRUE) * 100,
    n    = n(),
    .groups = "drop"
  )

p_age <- ggplot(age_sex_mental, aes(x=age, y=rate, color=sex_label)) +
  geom_line(linewidth=2) +
  geom_point(size=3) +
  scale_color_manual(values=c("Female"="#DC2626", "Male"="#2563EB")) +
  scale_x_continuous(breaks=seq(5, 17, by=1)) +
  scale_y_continuous(labels=function(x) paste0(x, "%")) +
  labs(
    title    = "Mental Illness Rate by Age and Sex",
    subtitle = "NCLS 2022 Bangladesh | Children & Youth aged 5–17",
    x        = "Age", y = "Prevalence (%)", color = NULL
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle    = element_text(color="#555555"),
    legend.position  = "top",
    panel.grid.minor = element_blank()
  )

ggsave("Fig4_Age_Sex_Trajectory.png", p_age,
       width=10, height=6, dpi=200, bg="white")
cat("✅ Fig4 fixed\n")

# Fix 3: Subgroup figure — neet ঠিক করে আবার বানান
overall_rate <- mean(df_imp$mentalsickness_exists=="Yes", na.rm=TRUE) * 100

subgroup_stats <- data.frame(
  Subgroup = c("Female", "Male", "Rural", "Urban",
               "NEET", "Non-NEET",
               "Has Disability", "No Disability",
               "Child Labour", "No Child Labour"),
  Rate = c(
    mean(df_imp$mentalsickness_exists[df_imp$sex==2]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$sex==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$urb==2]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$urb==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$neet) &
                                        df_imp$neet==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$neet) &
                                        df_imp$neet==0]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$any_disability==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[df_imp$any_disability==0]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$cl_notcl) &
                                        df_imp$cl_notcl==1]=="Yes", na.rm=TRUE) * 100,
    mean(df_imp$mentalsickness_exists[!is.na(df_imp$cl_notcl) &
                                        df_imp$cl_notcl==2]=="Yes", na.rm=TRUE) * 100
  )
)

p_subgroup <- ggplot(subgroup_stats,
                     aes(x=reorder(Subgroup, Rate), y=Rate,
                         fill=Rate > overall_rate)) +
  geom_col(alpha=0.85, width=0.7) +
  geom_text(aes(label=sprintf("%.1f%%", Rate)),
            hjust=-0.15, size=3.8, fontface="bold") +
  scale_fill_manual(values=c("#2563EB","#DC2626"), guide="none") +
  scale_y_continuous(
    limits=c(0, max(subgroup_stats$Rate) * 1.25),
    labels=function(x) paste0(x, "%")
  ) +
  coord_flip() +
  labs(
    title    = "Mental Illness Prevalence by Subgroup",
    subtitle = sprintf("NCLS 2022 Bangladesh | Overall rate = %.1f%%", overall_rate),
    x=NULL, y="Prevalence (%)"
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title         = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle      = element_text(color="#555555"),
    panel.grid.minor   = element_blank(),
    panel.grid.major.y = element_blank()
  )

ggsave("Fig3_Subgroup_Prevalence.png", p_subgroup,
       width=10, height=7, dpi=200, bg="white")
cat("✅ Fig3 fixed\n")

# STEP 14 — Confusion Matrix (Best Model = XGBoost)
xgb_preds <- as.factor(ifelse(xgb_probs >= 0.5, "Yes", "No"))
xgb_actual <- test_data$mentalsickness_exists

cm_xgb <- confusionMatrix(xgb_preds, xgb_actual, positive="Yes")

cm_df <- as.data.frame(cm_xgb$table)
names(cm_df) <- c("Predicted", "Actual", "Freq")

p_cm <- ggplot(cm_df, aes(x=Actual, y=Predicted, fill=Freq)) +
  geom_tile(color="white", linewidth=1.5) +
  geom_text(aes(label=format(Freq, big.mark=",")),
            size=9, fontface="bold", color="white") +
  scale_fill_gradient(low="#BFDBFE", high="#1D4ED8") +
  labs(
    title    = "Confusion Matrix — XGBoost (Best Model)",
    subtitle = "Youth Mental Illness Prediction | NCLS 2022 Bangladesh",
    x="Actual", y="Predicted"
  ) +
  theme_minimal(base_size=13) +
  theme(
    plot.title    = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle = element_text(color="#555555"),
    legend.position = "none",
    axis.text     = element_text(size=12),
    panel.grid    = element_blank()
  )

ggsave("Fig5_Confusion_Matrix.png", p_cm,
       width=7, height=6, dpi=200, bg="white")
cat("✅ Step 14 done — Fig5_Confusion_Matrix.png saved\n")

# STEP 15 — SHAP Values (XGBoost)
library(shapviz)

shp <- shapviz(model_xgb, X_pred=x_test)

# Beeswarm plot
p_shap_bee <- sv_importance(shp, kind="beeswarm", max_display=15) +
  labs(
    title    = "SHAP Values — XGBoost",
    subtitle = "Youth Mental Illness Prediction | NCLS 2022 Bangladesh"
  ) +
  theme_minimal(base_size=11) +
  theme(
    plot.title    = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig6_SHAP_Beeswarm.png", p_shap_bee,
       width=11, height=8, dpi=200, bg="white")

# Bar plot
p_shap_bar <- sv_importance(shp, kind="bar", max_display=15) +
  labs(
    title    = "Mean |SHAP| — Feature Importance",
    subtitle = "XGBoost | NCLS 2022 Bangladesh"
  ) +
  theme_minimal(base_size=11) +
  theme(
    plot.title    = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig7_SHAP_Bar.png", p_shap_bar,
       width=10, height=7, dpi=200, bg="white")

cat("✅ Step 15 done — Fig6 & Fig7 saved\n")

# STEP 16 — NEET x Disability Interaction
int_data <- df_imp %>%
  filter(!is.na(mentalsickness_exists), !is.na(neet)) %>%
  mutate(
    mental   = as.integer(mentalsickness_exists == "Yes"),
    neet_lbl = factor(neet, levels=c(0,1),
                      labels=c("Non-NEET","NEET")),
    dis_lbl  = factor(any_disability, levels=c(0,1),
                      labels=c("No Disability","Has Disability"))
  ) %>%
  group_by(neet_lbl, dis_lbl) %>%
  summarise(
    rate = mean(mental, na.rm=TRUE) * 100,
    n    = n(),
    .groups = "drop"
  )

print(int_data)

p_int <- ggplot(int_data,
                aes(x=neet_lbl, y=rate, fill=dis_lbl)) +
  geom_col(position="dodge", alpha=0.85, width=0.6) +
  geom_text(aes(label=sprintf("%.1f%%\n(n=%s)", rate,
                              format(n, big.mark=","))),
            position=position_dodge(0.6),
            vjust=-0.3, size=3.5, fontface="bold") +
  scale_fill_manual(values=c("#2563EB","#DC2626")) +
  scale_y_continuous(
    limits=c(0, max(int_data$rate) * 1.35),
    labels=function(x) paste0(x, "%")
  ) +
  labs(
    title    = "Mental Illness Rate by NEET Status & Disability",
    subtitle = "NCLS 2022 Bangladesh",
    x=NULL, y="Prevalence (%)", fill=NULL
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title         = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle      = element_text(color="#555555"),
    legend.position    = "top",
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_blank()
  )

ggsave("Fig8_NEET_Disability_Interaction.png", p_int,
       width=9, height=6, dpi=200, bg="white")
cat("✅ Step 16 done — Fig8 saved\n")

# STEP 17 — সব Results Save করুন
library(flextable)

# Performance table
ft <- flextable(results) %>%
  set_header_labels(
    Model       = "Model",
    AUC_ROC     = "AUC-ROC",
    F1          = "F1-Score",
    Sensitivity = "Sensitivity",
    Specificity = "Specificity",
    Accuracy    = "Accuracy"
  ) %>%
  bold(part="header") %>%
  bold(i=which.max(results$AUC_ROC)) %>%
  bg(i=which.max(results$AUC_ROC), bg="#DBEAFE") %>%
  bg(part="header", bg="#2563EB") %>%
  color(part="header", color="white") %>%
  align(align="center", part="all") %>%
  align(j=1, align="left", part="body") %>%
  autofit() %>%
  set_caption("Model Performance — Youth Mental Illness Prediction | NCLS 2022")

save_as_image(ft, "Table1_Model_Performance.png", res=200)

# RData save
save(model_lr, model_rf, model_xgb, model_gbm,
     results, df_imp, shp,
     file="mental_health_neet_models.RData")

# CSV save
write.csv(results, "model_performance_results.csv", row.names=FALSE)

cat("✅ সব শেষ!\n\n")
cat("📊 Figures:\n")
cat("  Fig1_ROC_Curves.png\n")
cat("  Fig2a_VIP_RandomForest.png\n")
cat("  Fig2b_VIP_GradientBoosting.png\n")
cat("  Fig2c_VIP_XGBoost.png\n")
cat("  Fig3_Subgroup_Prevalence.png\n")
cat("  Fig4_Age_Sex_Trajectory.png\n")
cat("  Fig5_Confusion_Matrix.png\n")
cat("  Fig6_SHAP_Beeswarm.png\n")
cat("  Fig7_SHAP_Bar.png\n")
cat("  Fig8_NEET_Disability_Interaction.png\n")
cat("  Table1_Model_Performance.png\n\n")
cat("💾 Data:\n")
cat("  mental_health_neet_models.RData\n")
cat("  model_performance_results.csv\n\n")
cat("🏆 Best Model: XGBoost (AUC = 0.9984)\n")

# Fix Fig2b — Log scale without factor issue
imp_gbm <- varImp(model_gbm)$importance
imp_gbm$Feature <- rownames(imp_gbm)
imp_gbm <- imp_gbm %>%
  arrange(Overall) %>%
  tail(15)

p_vip_gbm2 <- ggplot(imp_gbm,
                     aes(x=reorder(Feature, Overall), y=Overall)) +
  geom_col(fill="#D97706", alpha=0.85) +
  scale_y_log10() +
  coord_flip() +
  labs(
    title    = "Variable Importance — Gradient Boosting (Log Scale)",
    subtitle = "Top 15 Predictors of Youth Mental Illness | NCLS 2022",
    x=NULL, y="Importance (log scale)"
  ) +
  theme_minimal(base_size=12) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=13),
    plot.subtitle    = element_text(color="#555555"),
    panel.grid.minor = element_blank()
  )

ggsave("Fig2b_VIP_GradientBoosting_log.png", p_vip_gbm2,
       width=10, height=7, dpi=200, bg="white")
cat("✅ Fig2b fixed\n")

# Fix Fig1 — GB আলাদা করুন
p_roc2 <- ggplot(roc_df, aes(x=FPR, y=TPR, color=Model, linetype=Model)) +
  geom_line(linewidth=2) +
  geom_abline(slope=1, intercept=0, linetype="dotted", color="#9CA3AF") +
  scale_color_manual(values=c("#1D4ED8","#16A34A","#D97706","#DC2626")) +
  scale_linetype_manual(values=c("dashed","solid","solid","solid")) +
  scale_x_continuous(labels=scales::percent) +
  scale_y_continuous(labels=scales::percent) +
  labs(
    title    = "ROC Curves — Youth Mental Illness Prediction",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold Cross-Validation",
    x="False Positive Rate", y="True Positive Rate",
    color=NULL, linetype=NULL
  ) +
  theme_minimal(base_size=13) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle    = element_text(color="#555555"),
    legend.position  = "bottom",
    legend.text      = element_text(size=9),
    panel.grid.minor = element_blank()
  )

ggsave("Fig1_ROC_Curves_v2.png", p_roc2,
       width=9, height=7, dpi=200, bg="white")
cat("✅ Fig1 fixed\n")

# Fig1 Final Fix — প্রতিটি model আলাদা color + linetype
roc_df_final <- bind_rows(
  data.frame(FPR=1-roc_lr$specificities,  TPR=roc_lr$sensitivities,
             Model="Logistic Regression",  AUC=round(as.numeric(auc(roc_lr)),4)),
  data.frame(FPR=1-roc_rf$specificities,  TPR=roc_rf$sensitivities,
             Model="Random Forest",        AUC=round(as.numeric(auc(roc_rf)),4)),
  data.frame(FPR=1-roc_xgb$specificities, TPR=roc_xgb$sensitivities,
             Model="XGBoost",              AUC=round(as.numeric(auc(roc_xgb)),4)),
  data.frame(FPR=1-roc_gbm$specificities, TPR=roc_gbm$sensitivities,
             Model="Gradient Boosting",    AUC=round(as.numeric(auc(roc_gbm)),4))
) %>%
  mutate(Label=paste0(Model, " (AUC=", AUC, ")"))

# আলাদা linetype দিয়ে আলাদা করুন
p_roc_final <- ggplot(roc_df_final,
                      aes(x=FPR, y=TPR, color=Label, linetype=Label)) +
  geom_line(linewidth=1.8) +
  geom_abline(slope=1, intercept=0, linetype="dotted", color="#9CA3AF", linewidth=0.8) +
  scale_color_manual(values=c(
    grep("Gradient", unique(roc_df_final$Label), value=TRUE) ,
    grep("Logistic", unique(roc_df_final$Label), value=TRUE) ,
    grep("Random",   unique(roc_df_final$Label), value=TRUE) ,
    grep("XGBoost",  unique(roc_df_final$Label), value=TRUE)
  ) %>% {setNames(c("#1D4ED8","#16A34A","#D97706","#DC2626"), unique(roc_df_final$Label))}) +
  scale_linetype_manual(values=setNames(
    c("dashed","solid","dotdash","solid"),
    unique(roc_df_final$Label)
  )) +
  scale_x_continuous(labels=scales::percent) +
  scale_y_continuous(labels=scales::percent) +
  annotate("text", x=0.45, y=0.45, label="Random\nClassifier",
           color="#9CA3AF", size=3.5, angle=35) +
  labs(
    title    = "ROC Curves — Youth Mental Illness Prediction",
    subtitle = "Bangladesh NCLS 2022 | 5-Fold Cross-Validation",
    x="False Positive Rate", y="True Positive Rate",
    color=NULL, linetype=NULL
  ) +
  theme_minimal(base_size=13) +
  theme(
    plot.title       = element_text(face="bold", color="#1A1A2E", size=14),
    plot.subtitle    = element_text(color="#555555"),
    legend.position  = "bottom",
    legend.text      = element_text(size=9),
    legend.key.width = unit(1.5, "cm"),
    panel.grid.minor = element_blank()
  ) +
  guides(color=guide_legend(nrow=2), linetype=guide_legend(nrow=2))

ggsave("Fig1_ROC_Curves_final.png", p_roc_final,
       width=9, height=7.5, dpi=200, bg="white")
cat("✅ Fig1 final done\n")

# XGBoost metrics যোগ করুন
xgb_preds_factor <- factor(
  ifelse(xgb_probs >= 0.5, "Yes", "No"),
  levels = c("No", "Yes")
)
xgb_cm <- confusionMatrix(xgb_preds_factor,
                          test_data$mentalsickness_exists,
                          positive = "Yes")

# Results table update করুন
results[results$Model == "XGBoost", "F1"]          <- round(xgb_cm$byClass["F1"], 4)
results[results$Model == "XGBoost", "Sensitivity"] <- round(xgb_cm$byClass["Sensitivity"], 4)
results[results$Model == "XGBoost", "Specificity"] <- round(xgb_cm$byClass["Specificity"], 4)
results[results$Model == "XGBoost", "Accuracy"]    <- round(xgb_cm$overall["Accuracy"], 4)

print(results)

# Table আবার save করুন
ft2 <- flextable(results) %>%
  set_header_labels(Model="Model", AUC_ROC="AUC-ROC", F1="F1-Score",
                    Sensitivity="Sensitivity", Specificity="Specificity",
                    Accuracy="Accuracy") %>%
  bold(part="header") %>%
  bold(i=which.max(results$AUC_ROC)) %>%
  bg(i=which.max(results$AUC_ROC), bg="#DBEAFE") %>%
  bg(part="header", bg="#2563EB") %>%
  color(part="header", color="white") %>%
  align(align="center", part="all") %>%
  align(j=1, align="left", part="body") %>%
  autofit() %>%
  set_caption("Model Performance — Youth Mental Illness Prediction | NCLS 2022")

save_as_image(ft2, "Table1_Model_Performance_final.png", res=200)
write.csv(results, "model_performance_results_final.csv", row.names=FALSE)
cat("✅ Table1 fixed\n")