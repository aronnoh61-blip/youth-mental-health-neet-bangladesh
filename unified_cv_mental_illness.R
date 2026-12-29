# ==============================================================================
# unified_cv_mental_illness.R
# Psychosocial distress symptoms among working children, NCLS 2022 Bangladesh
#
# ONE script, ONE cross-validation scheme for all four classifiers
# (Logistic Regression, Random Forest, Gradient Boosting, XGBoost).
#
# Leakage controls (answers Reviewer 3, comment 1):
#   * `neet` and `wgt_final` are NOT predictors.
#   * The outcome is NOT used for imputation (no imputation is needed in the final sample).
#   * Imputation is fitted on the TRAINING fold only (test rows are passed to
#     mice with `ignore = TRUE`, so they are filled in but never shape the model).
#   * Oversampling (ROSE) is optional and, if used, is applied to the TRAINING fold only.
#     In the final analysis (prevalence ~27%) no oversampling is used.
#   * All out-of-fold (OOF) predictions are pooled for ROC / threshold / table.
#
# Run top to bottom. Set DATA_PATH below (raw NCLS csv) or pre-define `dat`.
# Needs: ROSE, pROC, ranger, gbm, xgboost, mice, ggplot2   (optional: shapviz)
# ==============================================================================

suppressPackageStartupMessages({
  library(ROSE); library(pROC); library(ranger); library(gbm)
  library(mice); library(ggplot2)
})

# ---- settings (override by defining them before sourcing) --------------------
if (!exists("SEED"))      SEED      <- 42
if (!exists("K"))         K         <- 5
if (!exists("ROSE_P"))    ROSE_P    <- 0.35        # positive share after ROSE
if (!exists("IMPUTE"))    IMPUTE    <- "mice"      # "mice" or "median"
if (!exists("GEO_IMPUTE"))GEO_IMPUTE<- "median"    # faster for 8 holdout fits
if (!exists("RUN_SHAP"))  RUN_SHAP  <- TRUE
if (!exists("OUT_DIR"))   OUT_DIR   <- "results_symptoms"
# The outcome is only recorded for ages 5-17 (every case is <=17; ages 18-29 are
# all coded 0 = structurally "not asked"). Keeping them inflates AUC, so restrict.
if (!exists("AGE_MIN"))   AGE_MIN   <- 5
if (!exists("AGE_MAX"))   AGE_MAX   <- 17
if (!exists("DATA_PATH")) DATA_PATH <- "NCLS22_Microdata_FINAL_RAW.csv"
# ASKED_ONLY = TRUE keeps only children for whom the mental-health item was actually
# asked (raw column `hmental` not missing). The derived outcome is coded 0 for everyone
# else, so those zeros are "not applicable", not "no illness".
if (!exists("ASKED_ONLY")) ASKED_ONLY <- FALSE
# OUTCOME_DEF: "legacy"   = BBS-derived mentalsickness_exists (flags a child if ANY of the six
#                           psychosocial items HAZ.40-45 is 'Yes', including the two PROTECTIVE
#                           items 'has someone to talk to' and 'proud of work');
#              "symptoms" = 1 if the child answered 'Yes' to ANY of the four symptom items
#                           HAZ.40-43 (headaches/stomach-aches, tired, unhappy/tearful, worried/
#                           nervous); 0 if 'No' to all four; items answered only 'don't know/refuse'
#                           are excluded. Only children who were asked the module are included.
if (!exists("OUTCOME_DEF")) OUTCOME_DEF <- "symptoms"
if (OUTCOME_DEF == "symptoms") ASKED_ONLY <- TRUE
if (!exists("USE_ROSE"))   USE_ROSE   <- !ASKED_ONLY   # outcome is ~70% positive when ASKED_ONLY
dir.create(OUT_DIR, showWarnings = FALSE)

# Fixed hyper-parameters (chosen a priori; the earlier caret tuning was done on
# leaked data, so it is not reused to select anything here).
HP <- list(
  rf  = list(num.trees = 300, mtry = 7),
  gbm = list(n.trees = 200, interaction.depth = 5, shrinkage = 0.1, n.minobsinnode = 10),
  xgb = list(max_depth = 6, eta = 0.05, subsample = 0.8, colsample_bytree = 0.8, nrounds = 200)
)

# ==============================================================================
# 1. DATA  (same variables / engineering as Ml.R Steps 3-4, WITHOUT neet)
# ==============================================================================
FEATURES <- c(
  "age", "sex", "edu_broad", "educ_level", "marital", "migrtn", "training", "rel",
  "urb", "div", "hhsize", "hhgsize", "hh_emp_new_has", "cls_head",
  "edu_sex_head_all", "social_hou_21_security", "strategic_hou_24_hh",
  "affected_hh", "hou_01", "hou_04", "hou_05", "hou_07", "hou_09", "hou_11", "hou_12",
  "disability_score", "any_disability", "hh_health_burden", "any_injury_violence",
  "cl_notcl", "pr_withdrawn_hou_20_school", "pr_covid19_hou_22_hh"
)
stopifnot(!"neet" %in% FEATURES, !"wgt_final" %in% FEATURES)
# Optional: drop predictors, e.g. DROP_FEATURES <- "any_injury_violence" (it comes from the
# same questionnaire block as the outcome, so report results with and without it).
if (exists("DROP_FEATURES")) FEATURES <- setdiff(FEATURES, DROP_FEATURES)

# ---- readable labels (used in figures and in the S1 variable dictionary) ----------------
DIV_NAMES <- c("10" = "Barishal", "20" = "Chattogram", "30" = "Dhaka", "35" = "Mymensingh",
               "40" = "Khulna", "50" = "Rajshahi", "55" = "Rangpur", "60" = "Sylhet")
VAR_INFO <- data.frame(
  variable = c("age","sex","edu_broad","educ_level","marital","migrtn","training","rel","urb","div",
               "hhsize","hhgsize","hh_emp_new_has","cls_head","edu_sex_head_all",
               "social_hou_21_security","strategic_hou_24_hh","affected_hh",
               "hou_01","hou_04","hou_05","hou_07","hou_09","hou_11","hou_12",
               "disability_score","any_disability","hh_health_burden","any_injury_violence",
               "cl_notcl","pr_withdrawn_hou_20_school","pr_covid19_hou_22_hh"),
  label = c("Age","Sex","Education level (broad)","Education level (detailed)","Marital status","Migration",
            "Vocational training","Religion","Residence (urban/rural)","Division",
            "Household size","Household size group","Employed household members",
            "Employment class of household head","Household head education/sex group",
            "Household receives social protection","Household reported any problem/shock",
            "Number of problems affecting the household (3 years)","Dwelling ownership","Roof material","Floor material",
            "Drinks boiled/bottled/filtered water","Cooking fuel","Occupation sector of household head",
            "Main source of household income","Disability score","Any disability",
            "Household health burden","Injury or violence at work","Child labour",
            "Child withdrawn from school for debt","COVID-19 reported as shock"),
  source = c("DEM roster","DEM roster","EDU module","EDU module","DEM_07 (not asked at ages 5-9)","DEM 1.2 Migration",
             "EDU 2.1 Vocational training","DEM_08","Sampling frame","Sampling frame",
             "DEM roster","Derived from household size","Derived from roster/work items","Derived","Derived",
             "HOU_21","HOU_22/HOU_24 (0 = no problem)","HOU_22 (count of ticked problems, excluding no problem)","HOU_01","HOU_04","HOU_05","HOU_07","HOU_09",
             "HOU_11","HOU_12","Derived from 7 functional-difficulty items","Derived (any difficulty)",
             "Derived from household health-condition items (HCH)","Derived from work-injury and workplace-violence items",
             "Derived by BBS (ILO resolution definition)","HOU_20","HOU_22 code 19"),
  stringsAsFactors = FALSE)
pretty_name <- function(cn) {                      # model.matrix names -> readable labels
  vapply(cn, function(x) {
    if (x %in% VAR_INFO$variable) return(VAR_INFO$label[VAR_INFO$variable == x])
    v <- VAR_INFO$variable[startsWith(x, VAR_INFO$variable) & nchar(x) > nchar(VAR_INFO$variable)]
    if (!length(v)) return(x)
    v <- v[which.max(nchar(v))]; lev <- substring(x, nchar(v) + 1)
    lab <- VAR_INFO$label[VAR_INFO$variable == v]
    if (v == "div" && lev %in% names(DIV_NAMES)) return(paste0("Division: ", DIV_NAMES[[lev]]))
    if (v == "cl_notcl" && lev == "2") return("Not in child labour")
    if (v == "sex" && lev == "2") return("Sex: female (vs male)")
    if (v == "marital" && lev == "not_asked") return("Marital status: not asked (ages 5-9)")
    paste0(lab, ": ", lev)
  }, character(1), USE.NAMES = FALSE)
}

if (!exists("dat")) {
  df_full <- read.csv(DATA_PATH, encoding = "latin1", stringsAsFactors = FALSE)
  keep <- c("mentalsickness_exists", "age", "sex", "marital", "rel", "migrtn",
            "edu_broad", "educ_level", "training", "urb", "div", "hhsize", "hhgsize",
            "hh_emp_new_has", "cls_head", "edu_sex_head_all", "social_hou_21_security",
            "strategic_hou_24_hh", "affected_hh",
            "hou_01", "hou_04", "hou_05", "hou_07", "hou_09", "hou_11", "hou_12",
            "dis_seeing", "dis_hearing", "dis_walking", "dis_remembering",
            "dis_takecare", "dis_speaking", "dis_personalcare",
            grep("^hch_", names(df_full), value = TRUE),
            "cl_notcl", "violnce_wp_exists", "Injuries_exists",
            "pr_withdrawn_hou_20_school", "pr_covid19_hou_22_hh", "wgt_final", "psu", "hmental", paste0("haz_", 40:45),
            grep("^hou_22[a-z]$", names(df_full), value = TRUE))
  df <- df_full[, intersect(keep, names(df_full))]
  cat("Outcome by age group in the FULL 5-29 file (check: no cases at 18+):\n")
  print(table(cut(df$age, c(4, 14, 17, 24, 29)), df$mentalsickness_exists, useNA = "ifany"))
  df <- df[df$age >= AGE_MIN & df$age <= AGE_MAX, ]
  if (ASKED_ONLY) {
    cat("Outcome among children aged 5-17 by whether the item was asked (hmental present):\n")
    print(table(asked = !is.na(df$hmental), outcome = df$mentalsickness_exists, useNA = "ifany"))
    df <- df[!is.na(df$hmental), ]
  }
  if (OUTCOME_DEF == "symptoms") {
    sym <- df[, paste0("haz_", 40:43)]
    anyyes <- rowSums(sym == 1, na.rm = TRUE) > 0
    allno  <- rowSums(sym == 2, na.rm = TRUE) == 4
    df$mentalsickness_exists <- ifelse(anyyes, 1, ifelse(allno, 0, NA))
    cat("Symptom outcome (any 'Yes' to HAZ.40-43): ")
    print(table(df$mentalsickness_exists, useNA = "ifany"))
  }

  # `affected_hh` in the microdata counts every ticked option of HOU_22, including 'no problem'
  # (code Z), so households with no problem and households with one problem both get 1.
  # We recompute it as the number of problems ticked, excluding 'no problem' (0 = none).
  lett <- setdiff(grep("^hou_22[a-z]$", names(df), value = TRUE), "hou_22z")
  df$affected_hh <- rowSums(!is.na(df[, lett, drop = FALSE]))
  dis_cols <- intersect(c("dis_seeing", "dis_hearing", "dis_walking", "dis_remembering",
                          "dis_takecare", "dis_speaking", "dis_personalcare"), names(df))
  df$disability_score <- rowSums(sapply(df[, dis_cols], function(x) as.numeric(as.numeric(x) > 1)), na.rm = TRUE)
  df$any_disability   <- as.integer(df$disability_score > 0)
  hch_cols <- grep("^hch_", names(df), value = TRUE)
  df$hh_health_burden <- rowSums(sapply(df[, hch_cols], function(x) as.numeric(x == 1)), na.rm = TRUE)
  df$any_injury_violence <- as.integer((df$violnce_wp_exists > 0) | (df$Injuries_exists > 0))
  for (v in c("sex", "urb", "div", "marital", "edu_broad", "rel", "cls_head", "cl_notcl"))
    df[[v]] <- as.factor(df[[v]])
  df$mentalsickness_exists <- factor(df$mentalsickness_exists, levels = c(0, 1), labels = c("No", "Yes"))
  df <- df[!is.na(df$mentalsickness_exists), ]
  # `marital` is only asked from age 15, so its NAs are structural ("not asked"),
  # not random: keep them as their own category instead of imputing.
  if (anyNA(df$marital)) {
    df$marital <- factor(df$marital, levels = c(levels(df$marital), "not_asked"))
    df$marital[is.na(df$marital)] <- "not_asked"
  }

  w   <- df$wgt_final
  grp <- paste(df$div, df$psu)           # cluster id for grouped cross-validation
  dat <- df[, c(FEATURES, "mentalsickness_exists")]
}
if (!exists("w")) w <- rep(1, nrow(dat))

X   <- dat[, FEATURES]
y   <- as.integer(dat$mentalsickness_exists == "Yes")
n   <- length(y)
div <- as.character(dat$div)
cat(sprintf("n = %d | positives = %d (%.2f%%) | features = %d\n",
            n, sum(y), 100 * mean(y), ncol(X)))
cat("Missing % by feature (only those > 0):\n")
print(round(100 * colMeans(is.na(X))[colSums(is.na(X)) > 0], 2))
write.csv(data.frame(feature = names(X), pct_missing = round(100 * colMeans(is.na(X)), 2)),
          file.path(OUT_DIR, "missingness_by_feature.csv"), row.names = FALSE)
dict <- merge(VAR_INFO, data.frame(variable = names(X),
              type = vapply(X, function(z) if (is.factor(z)) paste0("categorical (", nlevels(z), " levels)") else "numeric", ""),
              n_distinct = vapply(X, function(z) length(unique(z)), 1L),
              pct_missing = round(100 * colMeans(is.na(X)), 2)), by = "variable")
write.csv(dict[match(names(X), dict$variable), ], file.path(OUT_DIR, "S1_variable_dictionary.csv"), row.names = FALSE)

# ==============================================================================
# 2. HELPERS
# ==============================================================================
impute_fold <- function(Xtr, Xte, method = IMPUTE) {
  if (!anyNA(Xtr) && !anyNA(Xte)) return(list(train = Xtr, test = Xte))
  med_fill <- function() {
    for (v in names(Xtr)) if (anyNA(Xtr[[v]]) || anyNA(Xte[[v]])) {
      fill <- if (is.numeric(Xtr[[v]])) median(Xtr[[v]], na.rm = TRUE) else
        names(which.max(table(Xtr[[v]])))
      if (is.factor(Xtr[[v]])) fill <- factor(fill, levels = levels(Xtr[[v]]))
      Xtr[[v]][is.na(Xtr[[v]])] <- fill
      Xte[[v]][is.na(Xte[[v]])] <- fill
    }
    list(train = Xtr, test = Xte)
  }
  if (method == "median") return(med_fill())
  tryCatch({
    both <- rbind(Xtr, Xte)
    ign  <- c(rep(FALSE, nrow(Xtr)), rep(TRUE, nrow(Xte)))   # test rows never fit the model
    imp  <- mice(both, m = 1, maxit = 5, seed = SEED, ignore = ign, printFlag = FALSE)
    d    <- complete(imp, 1)
    list(train = d[seq_len(nrow(Xtr)), , drop = FALSE],
         test  = d[-seq_len(nrow(Xtr)), , drop = FALSE])
  }, error = function(e) {
    message("  mice failed (", conditionMessage(e), ") -> median/mode fallback")
    med_fill()
  })
}

rose_train <- function(Xtr, ytr) {
  if (!USE_ROSE) return(list(X = Xtr, y = ytr))
  d <- Xtr
  d$yy_ <- factor(ifelse(ytr == 1, "Yes", "No"), levels = c("No", "Yes"))
  r  <- ROSE(yy_ ~ ., data = d, p = ROSE_P, seed = SEED)$data
  Xr <- r[, setdiff(names(r), "yy_"), drop = FALSE]
  for (v in names(Xr)) if (is.factor(Xtr[[v]]))
    Xr[[v]] <- factor(as.character(Xr[[v]]), levels = levels(Xtr[[v]]))
  list(X = Xr, y = as.integer(r$yy_ == "Yes"))
}

mm <- function(d) model.matrix(~ ., data = d)[, -1, drop = FALSE]

# prior correction: ROSE trains at ROSE_P prevalence; map back to true prevalence
prior_correct <- function(p, pi_true, rho = ROSE_P) {
  if (!USE_ROSE) return(p)
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  o <- (p / (1 - p)) * (pi_true / (1 - pi_true)) / (rho / (1 - rho))
  o / (1 + o)
}

avg_prec <- function(y, p) {
  o <- order(p, decreasing = TRUE); yy <- y[o]
  sum((cumsum(yy) / seq_along(yy))[yy == 1]) / sum(yy)
}

cls_metrics <- function(y, p, thr, wt = NULL) {
  if (is.null(wt)) wt <- rep(1, length(y))
  pred <- as.integer(p >= thr)
  tp <- sum(wt[pred == 1 & y == 1]); fp <- sum(wt[pred == 1 & y == 0])
  fn <- sum(wt[pred == 0 & y == 1]); tn <- sum(wt[pred == 0 & y == 0])
  prec <- tp / (tp + fp); sens <- tp / (tp + fn)
  c(Sensitivity = sens, Specificity = tn / (tn + fp), Precision = prec,
    F1 = 2 * prec * sens / (prec + sens), Accuracy = (tp + tn) / (tp + tn + fp + fn))
}

# ---- model fitters: each returns P(Yes) for the test matrix ------------------
fit_lr <- function(Mtr, ytr, Mte) {
  tr <- as.data.frame(Mtr); tr$y_ <- ytr
  fit <- suppressWarnings(glm(y_ ~ ., data = tr, family = binomial()))
  suppressWarnings(predict(fit, as.data.frame(Mte), type = "response"))
}
fit_rf <- function(Mtr, ytr, Mte) {
  tr <- as.data.frame(Mtr); tr$y_ <- factor(ytr, levels = c(0, 1))
  fit <- ranger(y_ ~ ., data = tr, probability = TRUE, num.trees = HP$rf$num.trees,
                mtry = min(HP$rf$mtry, ncol(Mtr)), seed = SEED, num.threads = 0)
  predict(fit, as.data.frame(Mte))$predictions[, "1"]
}
fit_gbm <- function(Mtr, ytr, Mte) {
  set.seed(SEED)
  fit <- gbm.fit(x = as.data.frame(Mtr), y = ytr, distribution = "bernoulli",
                 n.trees = HP$gbm$n.trees, interaction.depth = HP$gbm$interaction.depth,
                 shrinkage = HP$gbm$shrinkage, n.minobsinnode = HP$gbm$n.minobsinnode,
                 verbose = FALSE)
  predict(fit, as.data.frame(Mte), n.trees = HP$gbm$n.trees, type = "response")
}
if (!exists("fit_xgb")) fit_xgb <- function(Mtr, ytr, Mte) {
  dtr <- xgboost::xgb.DMatrix(data = Mtr, label = ytr)
  fit <- xgboost::xgb.train(
    params = list(objective = "binary:logistic", eval_metric = "logloss",
                  max_depth = HP$xgb$max_depth, eta = HP$xgb$eta,
                  subsample = HP$xgb$subsample, colsample_bytree = HP$xgb$colsample_bytree,
                  seed = SEED),
    data = dtr, nrounds = HP$xgb$nrounds, verbose = 0)
  predict(fit, xgboost::xgb.DMatrix(data = Mte))
}
MODELS <- list("Logistic Regression" = fit_lr, "Random Forest" = fit_rf,
               "Gradient Boosting" = fit_gbm, "XGBoost" = fit_xgb)

# ==============================================================================
# 3. STRATIFIED 5-FOLD CV  (imputation + ROSE strictly inside the training fold)
# ==============================================================================
set.seed(SEED)
# stratified folds: shuffle within class, deal round-robin
folds <- vector("list", K)
idx_pos <- sample(which(y == 1)); idx_neg <- sample(which(y == 0))
fid <- integer(n)
fid[idx_pos] <- rep_len(seq_len(K), length(idx_pos))
fid[idx_neg] <- rep_len(sample(seq_len(K)), length(idx_neg))
for (k in seq_len(K)) folds[[k]] <- which(fid == k)

oof_raw  <- matrix(NA_real_, n, length(MODELS), dimnames = list(NULL, names(MODELS)))
oof_adj  <- oof_raw
fold_auc <- data.frame()
sens_xgb_median <- rep(NA_real_, n)   # sensitivity analysis 1: XGBoost + median/mode imputation
sens_xgb_nomar  <- rep(NA_real_, n)   # sensitivity analysis 2: XGBoost without `marital`

for (k in seq_len(K)) {
  cat(sprintf("\n=== Fold %d/%d ===\n", k, K))
  te <- folds[[k]]; tr <- setdiff(seq_len(n), te)

  imp <- impute_fold(X[tr, , drop = FALSE], X[te, , drop = FALSE], IMPUTE)
  rs  <- rose_train(imp$train, y[tr])
  Mtr <- mm(rs$X); Mte <- mm(imp$test)
  stopifnot(identical(colnames(Mtr), colnames(Mte)))
  cat(sprintf("  train real: n=%d pos=%.3f | after ROSE: n=%d pos=%.3f | test pos=%.3f\n",
              length(tr), mean(y[tr]), nrow(rs$X), mean(rs$y), mean(y[te])))
  pi_tr <- mean(y[tr])

  for (m in names(MODELS)) {
    p <- MODELS[[m]](Mtr, rs$y, Mte)
    oof_raw[te, m] <- p
    oof_adj[te, m] <- prior_correct(p, pi_tr)
    a <- as.numeric(auc(roc(y[te], p, quiet = TRUE, direction = "<")))
    fold_auc <- rbind(fold_auc, data.frame(Fold = k, Model = m, AUC = a))
    cat(sprintf("  %-20s AUC = %.4f\n", m, a))
  }

  # sensitivity 1: simple median/mode imputation instead of mice (XGBoost only)
  if (IMPUTE != "median") {
    imp2 <- impute_fold(X[tr, , drop = FALSE], X[te, , drop = FALSE], "median")
    rs2  <- rose_train(imp2$train, y[tr])
    sens_xgb_median[te] <- fit_xgb(mm(rs2$X), rs2$y, mm(imp2$test))
  }
  # sensitivity 2: drop `marital` altogether (XGBoost only)
  Xn_tr <- imp$train[, setdiff(names(imp$train), "marital"), drop = FALSE]
  Xn_te <- imp$test [, setdiff(names(imp$test),  "marital"), drop = FALSE]
  rs3 <- rose_train(Xn_tr, y[tr])
  sens_xgb_nomar[te] <- fit_xgb(mm(rs3$X), rs3$y, mm(Xn_te))
}

# ==============================================================================
# 4. POOLED OOF RESULTS  -> Table 2
# ==============================================================================
rows <- list(); thr_tab <- list()
for (m in names(MODELS)) {
  r   <- roc(y, oof_raw[, m], quiet = TRUE, direction = "<")
  ci  <- ci.auc(r, method = "delong")
  thr_raw <- coords(r, "best", best.method = "youden", ret = "threshold")$threshold[1]
  thr_adj <- coords(roc(y, oof_adj[, m], quiet = TRUE, direction = "<"), "best",
                    best.method = "youden", ret = "threshold")$threshold[1]
  mt  <- cls_metrics(y, oof_raw[, m], thr_raw)
  fa  <- fold_auc$AUC[fold_auc$Model == m]
  rows[[m]] <- data.frame(
    Model = m,
    AUC_pooled = round(as.numeric(auc(r)), 4),
    AUC_95CI   = sprintf("%.4f-%.4f", ci[1], ci[3]),
    AUC_fold_mean_sd = sprintf("%.4f +/- %.4f", mean(fa), sd(fa)),
    AvgPrecision = round(avg_prec(y, oof_raw[, m]), 4),
    F1 = round(mt["F1"], 4), Sensitivity = round(mt["Sensitivity"], 4),
    Specificity = round(mt["Specificity"], 4), Precision = round(mt["Precision"], 4),
    Accuracy = round(mt["Accuracy"], 4),
    Youden_thr_ROSE_scale = signif(thr_raw, 4),
    Youden_thr_true_prevalence_scale = signif(thr_adj, 4))
  thr_tab[[m]] <- thr_raw
}
table2 <- do.call(rbind, rows); rownames(table2) <- NULL
print(table2)
write.csv(table2, file.path(OUT_DIR, "Table2_model_performance.csv"), row.names = FALSE)
write.csv(fold_auc, file.path(OUT_DIR, "fold_level_AUC.csv"), row.names = FALSE)
write.csv(data.frame(row = seq_len(n), y = y, oof_raw), file.path(OUT_DIR, "oof_predictions.csv"), row.names = FALSE)

# sensitivity analyses (reviewer 2, point 8)
sens <- data.frame(
  Analysis = c("XGBoost, main (imputation per fold)", "XGBoost, median/mode imputation",
               "XGBoost, `marital` dropped"),
  AUC = round(c(as.numeric(auc(roc(y, oof_raw[, "XGBoost"], quiet = TRUE, direction = "<"))),
                if (all(is.na(sens_xgb_median))) NA else as.numeric(auc(roc(y, sens_xgb_median, quiet = TRUE, direction = "<"))),
                as.numeric(auc(roc(y, sens_xgb_nomar, quiet = TRUE, direction = "<")))), 4))
print(sens)
write.csv(sens, file.path(OUT_DIR, "sensitivity_imputation_marital.csv"), row.names = FALSE)

# weighted sensitivity/specificity of the best model (point estimates only;
# for design-based SEs use survey::svydesign with the real strata/PSU ids)
best <- table2$Model[which.max(table2$AUC_pooled)]
wm <- cls_metrics(y, oof_raw[, best], thr_tab[[best]], wt = w)
write.csv(data.frame(Model = best, t(round(wm, 4))),
          file.path(OUT_DIR, "weighted_metrics_best_model.csv"), row.names = FALSE)
cat("\nBest model by pooled AUC:", best, "\n")

# ==============================================================================
# 4b. GROUPED CROSS-VALIDATION BY PSU (children of one household/PSU never split
#     across training and test folds) -> checks for optimism from shared
#     household-level predictors (reviewer 3, comment 1)
# ==============================================================================
if (exists("grp") && length(unique(grp)) > K) {
  set.seed(SEED)
  ug <- unique(grp)
  gf <- sample(rep_len(seq_len(K), length(ug))); names(gf) <- ug
  fid_g <- unname(gf[grp])
  oof_g <- matrix(NA_real_, n, length(MODELS), dimnames = list(NULL, names(MODELS)))
  for (k in seq_len(K)) {
    cat(sprintf("\n=== Grouped fold %d/%d ===\n", k, K))
    te <- which(fid_g == k); tr <- which(fid_g != k)
    imp <- impute_fold(X[tr, , drop = FALSE], X[te, , drop = FALSE], IMPUTE)
    rs  <- rose_train(imp$train, y[tr])
    Mtr <- mm(rs$X); Mte <- mm(imp$test)
    for (m in names(MODELS)) oof_g[te, m] <- MODELS[[m]](Mtr, rs$y, Mte)
  }
  grouped <- do.call(rbind, lapply(names(MODELS), function(m) {
    r <- roc(y, oof_g[, m], quiet = TRUE, direction = "<"); ci <- ci.auc(r, method = "delong")
    data.frame(Model = m, AUC_grouped_by_PSU = round(as.numeric(auc(r)), 4),
               AUC_95CI = sprintf("%.4f-%.4f", ci[1], ci[3]),
               AUC_random_folds = table2$AUC_pooled[table2$Model == m])
  }))
  print(grouped)
  write.csv(grouped, file.path(OUT_DIR, "grouped_cv_by_PSU.csv"), row.names = FALSE)
}

# ==============================================================================
# 5. FIGURES
# ==============================================================================
cols <- c("Logistic Regression" = "#1D4ED8", "Random Forest" = "#16A34A",
          "Gradient Boosting" = "#D97706", "XGBoost" = "#DC2626")
roc_df <- do.call(rbind, lapply(names(MODELS), function(m) {
  r <- roc(y, oof_raw[, m], quiet = TRUE, direction = "<")
  data.frame(FPR = 1 - r$specificities, TPR = r$sensitivities,
             Label = sprintf("%s (AUC = %.3f)", m, as.numeric(auc(r))), Model = m)
}))
lab_cols <- setNames(cols[unique(roc_df$Model)], unique(roc_df$Label))
p1 <- ggplot(roc_df, aes(FPR, TPR, colour = Label)) +
  geom_line(linewidth = 1.1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dotted", colour = "grey55") +
  scale_colour_manual(values = lab_cols) +
  scale_x_continuous(labels = scales::percent) + scale_y_continuous(labels = scales::percent) +
  labs(x = "False positive rate", y = "True positive rate", colour = NULL) +
  theme_minimal(base_size = 13) + theme(legend.position = "bottom") +
  guides(colour = guide_legend(nrow = 2))
ggsave(file.path(OUT_DIR, "Fig1_ROC_curves.png"), p1, width = 9, height = 7.5, dpi = 300, bg = "white")
ggsave(file.path(OUT_DIR, "Fig1_ROC_curves.tiff"), p1, width = 9, height = 7.5, dpi = 300, bg = "white", compression = "lzw")

cm  <- table(Predicted = factor(as.integer(oof_raw[, best] >= thr_tab[[best]]), levels = c(1, 0), labels = c("Yes", "No")),
             Actual    = factor(y, levels = c(0, 1), labels = c("No", "Yes")))
cmd <- as.data.frame(cm)
p5 <- ggplot(cmd, aes(Actual, Predicted, fill = Freq)) +
  geom_tile(colour = "white", linewidth = 1.5) +
  geom_text(aes(label = format(Freq, big.mark = ",")), colour = "white", fontface = "bold", size = 9) +
  scale_fill_gradient(low = "#90CAF9", high = "#1A237E") +
  labs(x = "Observed (symptoms)", y = "Predicted (symptoms)") +
  theme_minimal(base_size = 13) + theme(legend.position = "none", panel.grid = element_blank())
ggsave(file.path(OUT_DIR, "Fig2_confusion_matrix.png"), p5, width = 8, height = 7, dpi = 300, bg = "white")
ggsave(file.path(OUT_DIR, "Fig2_confusion_matrix.tiff"), p5, width = 8, height = 7, dpi = 300, bg = "white", compression = "lzw")
print(cm)

# ==============================================================================
# 6. GEOGRAPHIC VALIDATION: leave-one-division-out (XGBoost)
#    avoids hand-picking two holdout divisions (reviewer 2, point 7)
# ==============================================================================
geo <- do.call(rbind, lapply(sort(unique(div)), function(d) {
  te <- which(div == d); tr <- which(div != d)
  imp <- impute_fold(X[tr, , drop = FALSE], X[te, , drop = FALSE], GEO_IMPUTE)
  rs  <- rose_train(imp$train, y[tr])
  p   <- fit_xgb(mm(rs$X), rs$y, mm(imp$test))
  r   <- roc(y[te], p, quiet = TRUE, direction = "<")
  data.frame(Heldout_division = d, n = length(te), n_pos = sum(y[te]),
             prevalence = round(mean(y[te]), 4), AUC = round(as.numeric(auc(r)), 4),
             AUC_CI = sprintf("%.3f-%.3f", ci.auc(r)[1], ci.auc(r)[3]))
}))
print(geo)
write.csv(geo, file.path(OUT_DIR, "geographic_leave_one_division_out.csv"), row.names = FALSE)

# ==============================================================================
# 7. SHAP on REAL (non-ROSE) rows, final XGBoost fitted on ROSE-ed full data
#    (interpretation only; performance numbers above come from the CV)
# ==============================================================================
if (RUN_SHAP && requireNamespace("xgboost", quietly = TRUE)) {
  set.seed(SEED)
  impf <- impute_fold(X, X[1:2, , drop = FALSE], IMPUTE)       # outcome-free imputation
  Xall <- impf$train
  rsf  <- rose_train(Xall, y)
  Mf   <- mm(rsf$X)
  fit  <- xgboost::xgb.train(
    params = list(objective = "binary:logistic", max_depth = HP$xgb$max_depth, eta = HP$xgb$eta,
                  subsample = HP$xgb$subsample, colsample_bytree = HP$xgb$colsample_bytree, seed = SEED),
    data = xgboost::xgb.DMatrix(data = Mf, label = rsf$y), nrounds = HP$xgb$nrounds, verbose = 0)
  samp <- sample(seq_len(n), min(10000, n))
  Mreal <- mm(Xall)[samp, colnames(Mf), drop = FALSE]
  contrib0 <- predict(fit, Mreal, predcontrib = TRUE)
  bias_col <- colnames(contrib0) %in% c("BIAS", "(Intercept)")
  baseline <- mean(contrib0[, bias_col])
  contrib  <- contrib0[, !bias_col, drop = FALSE]
  shap_tab <- data.frame(feature = colnames(contrib), label = pretty_name(colnames(contrib)),
                         mean_abs_SHAP = colMeans(abs(contrib)))
  shap_tab <- shap_tab[order(-shap_tab$mean_abs_SHAP), ]
  write.csv(shap_tab, file.path(OUT_DIR, "SHAP_mean_abs.csv"), row.names = FALSE)
  print(head(shap_tab, 15))
  if (requireNamespace("shapviz", quietly = TRUE)) tryCatch({
    Xs <- as.data.frame(Mreal[, colnames(contrib), drop = FALSE])
    colnames(Xs) <- pretty_name(colnames(contrib)); colnames(contrib) <- colnames(Xs)
    sv <- shapviz::shapviz(contrib, X = Xs, baseline = baseline)
    g3 <- shapviz::sv_importance(sv, kind = "beeswarm", max_display = 15)
    g4 <- shapviz::sv_importance(sv, kind = "bar", max_display = 15)
    ggsave(file.path(OUT_DIR, "Fig3_SHAP_beeswarm.png"), g3, width = 10, height = 7, dpi = 300, bg = "white")
    ggsave(file.path(OUT_DIR, "Fig3_SHAP_beeswarm.tiff"), g3, width = 10, height = 7, dpi = 300, bg = "white", compression = "lzw")
    ggsave(file.path(OUT_DIR, "Fig4_SHAP_bar.png"), g4, width = 10, height = 7, dpi = 300, bg = "white")
    ggsave(file.path(OUT_DIR, "Fig4_SHAP_bar.tiff"), g4, width = 10, height = 7, dpi = 300, bg = "white", compression = "lzw")
  }, error = function(e) message("SHAP figures failed: ", conditionMessage(e)))
}

writeLines(capture.output(sessionInfo()), file.path(OUT_DIR, "sessionInfo.txt"))
cat("\nDONE. All outputs in:", normalizePath(OUT_DIR), "\n")
