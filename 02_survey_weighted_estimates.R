# ==============================================================================
# 02_survey_weighted_estimates.R
# Survey-weighted estimates and data checks for the paper
# "Predicting psychosocial distress symptoms among working children in Bangladesh:
#  a machine learning analysis of the National Child Labour Survey 2022"
#
# Reproduces every survey-weighted number in the manuscript:
#   * weighted prevalence of >=1 distress symptom (overall, by child-labour status,
#     by age group, by respondent type)
#   * weighted checks against the official NCLS 2022 report (out of school, child labour)
#   * unweighted item-level percentages and symptom counts
# Design: PSUs as clusters, sampling weight `wgt_final` (Taylor linearisation).
#
# Needs: survey.  Set DATA_PATH to the raw NCLS 2022 csv (not included here).
# ==============================================================================
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu = "adjust")

if (!exists("DATA_PATH")) DATA_PATH <- "NCLS22_Microdata_FINAL_RAW.csv"
if (!exists("OUT_DIR"))   OUT_DIR   <- "results_weighted"
dir.create(OUT_DIR, showWarnings = FALSE)

df <- read.csv(DATA_PATH, encoding = "latin1", stringsAsFactors = FALSE)
kid <- df[df$age >= 5 & df$age <= 17, ]
cat("Children aged 5-17 in the file:", nrow(kid), "\n")

# ---- analytic sample: answered the psychosocial items (HAZ.40-45) -------------
asked <- kid[!is.na(kid$hmental), ]
cat("Children who answered the psychosocial items:", nrow(asked), "\n")
sym    <- asked[, paste0("haz_", 40:43)]
anyyes <- rowSums(sym == 1, na.rm = TRUE) > 0
allno  <- rowSums(sym == 2, na.rm = TRUE) == 4
asked$y <- ifelse(anyyes, 1, ifelse(allno, 0, NA))
dd <- asked[!is.na(asked$y), ]                      # 67 'don't know'/'refused' only are dropped
cat(sprintf("Analytic sample n = %d, cases = %d (%.2f%%)\n", nrow(dd), sum(dd$y), 100 * mean(dd$y)))

dd$psu_id  <- paste(dd$div, dd$psu)
dd$cl      <- factor(ifelse(dd$cl_notcl == 1, "Child labour", "Not child labour"))
dd$agegrp  <- cut(dd$age, c(4, 9, 14, 17), labels = c("5-9", "10-14", "15-17"))
dd$resp    <- factor(ifelse(dd$age <= 11, "5-11 (adult answered)", "12-17 (child answered)"))
des <- svydesign(ids = ~psu_id, weights = ~wgt_final, data = dd, nest = TRUE)

ci <- function(m) { x <- confint(m); c(est = 100 * coef(m), lo = 100 * x[, 1], hi = 100 * x[, 2]) }
tab <- list()
m <- svymean(~y, des); tab[["Overall"]] <- ci(m)
for (v in c("cl", "agegrp", "resp")) {
  r <- svyby(~y, as.formula(paste0("~", v)), des, svymean, vartype = "ci")
  for (i in seq_len(nrow(r))) tab[[paste(v, r[i, 1])]] <- 100 * c(est = r$y[i], lo = r$ci_l[i], hi = r$ci_u[i])
}
out <- data.frame(group = names(tab), do.call(rbind, tab), row.names = NULL)
out[, -1] <- round(out[, -1], 1)
print(out)
write.csv(out, file.path(OUT_DIR, "weighted_prevalence.csv"), row.names = FALSE)

# unweighted proportions by respondent type
unw <- aggregate(y ~ resp, dd, function(z) round(100 * mean(z), 1)); print(unw)

# ---- unweighted item-level descriptives (analytic sample) ---------------------
items <- data.frame(item = c("HAZ.40 headache/stomach-ache/sickness", "HAZ.41 tired", "HAZ.42 unhappy/tearful",
                             "HAZ.43 worried/nervous", "HAZ.44 someone to talk to (protective)", "HAZ.45 proud of work (protective)"),
                    pct_yes = round(100 * sapply(paste0("haz_", 40:45), function(v) mean(dd[[v]] == 1)), 1))
print(items); write.csv(items, file.path(OUT_DIR, "item_percentages.csv"), row.names = FALSE)
cat("Number of symptoms (HAZ.40-43) among analytic sample:\n"); print(table(rowSums(dd[, paste0("haz_", 40:43)] == 1)))
cat("Protective items among all 3,441 who answered (% yes): HAZ.44 =",
    round(100 * mean(asked$haz_44 == 1, na.rm = TRUE), 1), " HAZ.45 =", round(100 * mean(asked$haz_45 == 1, na.rm = TRUE), 1), "\n")

# ---- weighted checks against the official report ------------------------------
chk <- svydesign(ids = ~psu, weights = ~wgt_final, data = transform(kid, psu = paste(div, psu),
                 oos = as.integer(attendschl != 1), cl = as.integer(cl_notcl == 1)), nest = TRUE)
cat(sprintf("Weighted out-of-school (official 12.9%%): %.1f%%\n", 100 * coef(svymean(~oos, chk, na.rm = TRUE))))
cat(sprintf("Weighted child labour (official 4.4%%):  %.1f%%\n", 100 * coef(svymean(~cl,  chk, na.rm = TRUE))))
cat(sprintf("Weighted share who answered the psychosocial items: %.1f%% (official share in any form of work: 10.9%%)\n",
            100 * sum(kid$wgt_final[!is.na(kid$hmental)]) / sum(kid$wgt_final)))
