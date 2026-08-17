## 0. Setup
install.packages("civic.icarm")
library(civic.icarm)

## 1. Data acquisition 
## Adult Census Income dataset from UCI via raw URL.
## Two files (train + test) are concatenated following
url_train <- paste0(
  "https://archive.ics.uci.edu/ml/machine-learning-databases/",
  "adult/adult.data"
)
url_test  <- paste0(
  "https://archive.ics.uci.edu/ml/machine-learning-databases/",
  "adult/adult.test"
)

col_names <- c(
  "age", "workclass", "fnlwgt", "education",
  "education_num", "marital_status", "occupation",
  "relationship", "race", "sex",
  "capital_gain", "capital_loss", "hours_per_week",
  "native_country", "income"
)

train_raw <- read.csv(url_train, header = FALSE,
                      col.names = col_names,
                      strip.white = TRUE, na.strings = "?")
test_raw  <- read.csv(url_test,  header = FALSE,
                      col.names = col_names,
                      skip = 1,
                      strip.white = TRUE, na.strings = "?")

## The test file appends a trailing dot to income labelsremove it.
test_raw$income <- sub("\\.$", "", test_raw$income)

adult <- rbind(train_raw, test_raw)

## 2. Preprocessing 
## Drop rows with any missing values (~7 % of records).
adult <- na.omit(adult)

## Harmonise income to a clean binary factor.
adult$income <- factor(
  ifelse(adult$income %in% c(">50K", ">50K."), ">50K", "<=50K")
)

## Retain theoretically motivated predictors and protected attributes;
## drop fnlwgt (survey weight, not a substantive predictor) and
## education (redundant with education_num).
adult$fnlwgt    <- NULL
adult$education <- NULL

## Collapse race into a two-level factor to sharpen the fairness contrast
## while keeping the comparison interpretable.
adult$race_grp <- factor(
  ifelse(adult$race == "White", "White", "Non-White")
)

tab_race <- table(adult$race_grp, adult$income)

race_summary <- data.frame(
  Subgroup = rownames(tab_race),
  n        = rowSums(tab_race),
  n_gt50k  = tab_race[, ">50K"],
  pct_gt50k = round(100 * tab_race[, ">50K"] / rowSums(tab_race), 1)
)

print(race_summary)
cat("White + Non-White >50K:", sum(race_summary$n_gt50k), "\n")

## Crosstab sexo x income (computed on the CLEANED dataset, i.e. after
## na.omit() and after the same preprocessing pipeline used for the rest
## of the analysis, so that it reproduces the "after cleaning" figures
## reported in Table 1 of the manuscript).
tab_sex <- table(adult$sex, adult$income)
print(tab_sex)

sex_summary <- data.frame(
  Subgroup = rownames(tab_sex),
  n        = rowSums(tab_sex),
  n_gt50k  = tab_sex[, ">50K"],
  pct_gt50k = round(100 * tab_sex[, ">50K"] / rowSums(tab_sex), 1)
)
print(sex_summary)

cat("Total >50K (all):", sum(adult$income == ">50K"), "\n")
cat("Male + Female >50K:", sum(sex_summary$n_gt50k), "\n")

## Ensure categorical predictors are factors.
fac_cols <- c("workclass", "marital_status", "occupation",
              "relationship", "native_country", "sex",
              "race", "race_grp")
adult[fac_cols] <- lapply(adult[fac_cols], factor)

cat("Dataset dimensions after cleaning:", nrow(adult), "x", ncol(adult), "\n")
cat("Income distribution:\n")
print(prop.table(table(adult$income)))
cat("Sex distribution:\n")
print(prop.table(table(adult$sex)))
cat("Race group distribution:\n")
print(prop.table(table(adult$race_grp)))

## 3. Train / test split 
## Stratified 75/25 split on the outcome.
splits <- civic_split(adult, prop = 0.75,
                      seed = 2025L, stratify = "income")
train  <- splits$train
test   <- splits$test

cat("Training set:", nrow(train), "rows\n")
cat("Test set:    ", nrow(test),  "rows\n")

## 4. Fit three models via civic_fit() 
## Model 1: Logistic regression (interpretable baseline)
m_logit <- civic_fit(
  income ~ age + education_num + hours_per_week +
    capital_gain + capital_loss + workclass +
    marital_status + occupation + relationship +
    sex + race_grp + native_country,
  data    = train,
  model   = "logistic",
  seed    = 2025L,
  positive = ">50K"
)

## Model 2: CART decision tree
m_cart  <- civic_fit(
  income ~ age + education_num + hours_per_week +
    capital_gain + capital_loss + workclass +
    marital_status + occupation + relationship +
    sex + race_grp + native_country,
  data    = train,
  model   = "cart",
  seed    = 2025L,
  positive = ">50K"
)

## Model 3: L1-penalised logistic regression (glmnet)
m_l1 <- civic_fit(
  income ~ age + education_num + hours_per_week +
    capital_gain + capital_loss + workclass +
    marital_status + occupation + relationship +
    sex + race_grp + native_country,
  data    = train,
  model   = "logistic_l1",
  seed    = 2025L,
  positive = ">50K"
)

##5. Global performance comparison
model_list <- list(Logistic = m_logit, CART = m_cart, `Logistic L1` = m_l1)

cmp <- civic_compare(
  models     = model_list,
  test_data  = test,
  outcome    = "income",
  protected  = "sex",
  positive   = ">50K",
  threshold  = 0.5
)
print(cmp)

p_comparison <- civic_plot_comparison(
  cmp,
  title = "Model comparison: accuracy, F1, max TPR gap, min DP ratio"
)

## 6. Fairness audit: sex 
## Using logistic regression as the reference model for the audit
## (most common in deployed credit-scoring contexts).
fair_sex <- civic_fairness(
  m_logit, test,
  outcome   = "income",
  protected = "sex",
  positive  = ">50K",
  threshold = 0.5
)
print(fair_sex)

p_fair_sex_acc <- civic_plot_fairness(
  fair_sex, metric = "acc",
  title    = "Accuracy by sex (Logistic regression)",
  ref_line = mean(as.numeric(test$income == ">50K"))
)

p_fair_sex_tpr <- civic_plot_fairness(
  fair_sex, metric = "tpr",
  title    = "True positive rate by sex",
  ref_line = NULL
)

p_fair_sex_fpr <- civic_plot_fairness(
  fair_sex, metric = "fpr",
  title    = "False positive rate by sex"
)

## Equity summary scalars
eq_sex <- civic_equity_summary(fair_sex)
cat("\n=== Equity summary (sex) ===\n")
print(eq_sex)

## IMPORTANT: civic_equity_summary(fair_sex) reports min_dp_ratio = 1 and
## disparate_impact_pass = TRUE for this audit. That does NOT match the
## conventional four-fifths disadvantaged/reference-group ratio computed
## directly from fair_sex$rate_pos below (~0.30, a FAIL). We could not
## determine from the package documentation what internal quantity
## min_dp_ratio actually returns for a two-group audit, and it visibly
## disagrees with the group rates in the same fair_sex object, so it is
## NOT used as this chapter's disparate-impact conclusion. The explicit
## calculation below is used instead for every DP-ratio statement in the
## manuscript (Table 4 / Section 5.2 / audit notes / scorecard notes).
rate_pos_female <- fair_sex$rate_pos[fair_sex$Group == "Female"]
rate_pos_male   <- fair_sex$rate_pos[fair_sex$Group == "Male"]
di_ratio_sex    <- rate_pos_female / rate_pos_male
cat(sprintf("\nExplicit DI ratio (Female/Male) = %.4f\n", di_ratio_sex))
cat(sprintf("Four-fifths rule (>= 0.80 required): %s\n",
            ifelse(di_ratio_sex >= 0.8, "PASS", "FAIL")))
cat(sprintf("(civic_equity_summary min_dp_ratio = %.4f, disparate_impact_pass = %s -- NOT used, see note above)\n",
            eq_sex$min_dp_ratio, eq_sex$disparate_impact_pass))

## 7. Fairness audit: race 
fair_race <- civic_fairness(
  m_logit, test,
  outcome   = "income",
  protected = "race_grp",
  positive  = ">50K",
  threshold = 0.5
)
print(fair_race)

p_fair_race_tpr <- civic_plot_fairness(
  fair_race, metric = "tpr",
  title    = "True positive rate by race group"
)

p_fair_race_dp  <- civic_plot_fairness(
  fair_race, metric = "dp_ratio",
  title    = "Disparate impact ratio by race group",
  ref_line = 0.8   # the 80% rule threshold
)

eq_race <- civic_equity_summary(fair_race)
cat("\n=== Equity summary (race) ===\n")
print(eq_race)

## IMPORTANT (same caveat as for sex above): p_fair_race_dp, produced by
## civic_plot_fairness(fair_race, metric = "dp_ratio", ref_line = 0.8),
## plots civic.icarm's internal dp_ratio composite (Non-White = 1,
## White ~ 1.75 in the executed run), which places BOTH groups above the
## 0.8 reference line. This does NOT match, and should not be read as,
## the conventional four-fifths disadvantaged/reference-group ratio
## computed explicitly below (di_ratio_race ~ 0.51, a FAIL). The plot
## panel is NOT used as this chapter's race disparate-impact conclusion;
## the explicit calculation immediately below is used instead.

## Explicit DI ratio for race, same rationale as sex above.
rate_pos_nonwhite <- fair_race$rate_pos[fair_race$Group == "Non-White"]
rate_pos_white    <- fair_race$rate_pos[fair_race$Group == "White"]
di_ratio_race     <- rate_pos_nonwhite / rate_pos_white
cat(sprintf("\nExplicit DI ratio (Non-White/White) = %.4f\n", di_ratio_race))
cat(sprintf("Four-fifths rule (>= 0.80 required): %s\n",
            ifelse(di_ratio_race >= 0.8, "PASS", "FAIL")))

## 8. Equalized-odds curves (per-group ROC) 
## Thresholds are swept explicitly over seq(0.05, 0.95, by = 0.05),
## matching Listing 8 (lst:eoc) in the manuscript.
eoc_sex <- civic_equalized_odds_curve(
  m_logit, test,
  outcome    = "income",
  protected  = "sex",
  positive   = ">50K",
  thresholds = seq(0.05, 0.95, by = 0.05)
)
p_roc_sex  <- civic_plot_roc_groups(
  eoc_sex,
  title = "Per-group ROC curves: Male vs Female"
)

eoc_race <- civic_equalized_odds_curve(
  m_logit, test,
  outcome    = "income",
  protected  = "race_grp",
  positive   = ">50K",
  thresholds = seq(0.05, 0.95, by = 0.05)
)
p_roc_race <- civic_plot_roc_groups(
  eoc_race,
  title = "Per-group ROC curves: White vs Non-White"
)


## 9. Probability calibration 
cal <- civic_calibrate(
  m_logit, test,
  outcome  = "income",
  positive = ">50K",
  n_bins   = 10L
)
print(cal)
cat("Brier score:", cal$brier_score, "\n")
cat("ECE:        ", cal$ece,         "\n")

p_calibration <- civic_plot_calibration(
  cal,
  title = "Calibration curve — Logistic regression"
)

## 10. Threshold analysis 
y_prob_test <- predict(m_logit, test, type = "prob")[, ">50K"]
thr_tbl <- civic_thresholds(
  y_true    = test$income,
  y_prob    = y_prob_test,
  positive  = ">50K",
  thresholds = seq(0.1, 0.9, by = 0.05)
)

p_thresholds <- civic_plot_thresholds(
  thr_tbl,
  metrics = c("accuracy", "recall", "precision", "f1"),
  title   = "Threshold sensitivity: accuracy, recall, precision, F1"
)

## 11. Global feature importance 
expl <- civic_explain(m_logit, data = train)
p_importance <- civic_plot_importance(
  expl,
  title = "Global variable importance — Logistic regression"
)

## 12. Audit trail (JSON) 
audit_json <- civic_audit(
  m_logit,
  metrics  = civic_metrics(
    test$income,
    predict(m_logit, test),
    y_prob    = y_prob_test,
    positive  = ">50K"
  ),
  fairness = fair_sex,
  analyst  = "Julia Soares de Souza",
  notes    = paste(
    "Logistic regression baseline on Adult Census Income.",
    "EO gap (sex) = 0.100; max TPR gap = 0.100; max FPR gap = 0.080.",
    "DP ratio (sex) = 0.30 (Female/Male rate_pos, computed explicitly):",
    "disparate-impact FAIL (below the 80% threshold).",
    "Note: civic_equity_summary()$min_dp_ratio reports 1 / PASS for this",
    "audit; that package field is NOT the four-fifths ratio and is",
    "superseded here by the explicit rate_pos calculation above.",
    "Threshold 0.5 triggers adverse-impact review on positive-rate basis."
  )
)

## Write audit trail to disk.
writeLines(audit_json, "audit_trail.json")
cat("Audit trail written to audit_trail.json\n")

## 13. Civic scorecard
civic_scorecard(
  m_logit,
  test_data = test,
  outcome   = "income",
  protected = "sex",
  positive  = ">50K",
  analyst   = "Julia Soares de Souza",
  project   = "Labour Market Fairness Audit — LISA 2020"
)

## 14. Save figures for LaTeX
if (!requireNamespace("ggplot2", quietly = TRUE))
  install.packages("ggplot2", quiet = TRUE)
library(ggplot2)

save_fig <- function(p, name, w = 5.5, h = 3.8) {
  ggsave(paste0("fig_", name, ".png"), plot = p,
         width = w, height = h, device = "png")
}

save_fig(p_comparison,    "comparison")
save_fig(p_fair_sex_acc,  "fair_sex_acc")
save_fig(p_fair_sex_tpr,  "fair_sex_tpr")
save_fig(p_fair_race_tpr, "fair_race_tpr")
save_fig(p_fair_race_dp,  "fair_race_dp")
save_fig(p_roc_sex,       "roc_sex")
save_fig(p_roc_race,      "roc_race",   w = 5.5, h = 4.2)
save_fig(p_calibration,   "calibration")
save_fig(p_thresholds,    "thresholds")
save_fig(p_importance,    "importance")

cat("\nAll figures saved as PDF.\n")

## 15. Extra figures (beyond the chapter) 
## These complement the audit above: per-group calibration (the
## "Extensions" idea from the chapter, now actually implemented),
## per-group threshold sweeps, predicted-probability distributions,
## and a sex x race base-rate heatmap.

## 15.1 Per-group calibration: sex 
cal_male   <- civic_calibrate(m_logit, subset(test, sex == "Male"),
                              outcome = "income", positive = ">50K",
                              n_bins = 10L)
cal_female <- civic_calibrate(m_logit, subset(test, sex == "Female"),
                              outcome = "income", positive = ">50K",
                              n_bins = 10L)
cat(sprintf("ECE (Male): %.3f | ECE (Female): %.3f\n",
            cal_male$ece, cal_female$ece))

bins_to_df <- function(cal_obj, label) {
  df <- as.data.frame(cal_obj$bins)
  df$group <- label
  df
}
cal_sex_df <- rbind(bins_to_df(cal_male, "Male"),
                    bins_to_df(cal_female, "Female"))

p_cal_by_sex <- ggplot(cal_sex_df,
                       aes(x = mean_pred, y = obs_freq, color = group)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2) +
  scale_color_manual(values = c(Male = "#2c7fb8", Female = "#d95f0e")) +
  labs(title    = "Per-group calibration: Male vs Female",
       subtitle = sprintf("ECE (Male) = %.3f | ECE (Female) = %.3f",
                          cal_male$ece, cal_female$ece),
       x = "Mean predicted probability", y = "Empirical positive rate",
       color = "Sex") +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  theme_minimal(base_size = 12)
save_fig(p_cal_by_sex, "extra_calibration_by_sex")

## 15.2 Per-group calibration: race
cal_white    <- civic_calibrate(m_logit, subset(test, race_grp == "White"),
                                outcome = "income", positive = ">50K",
                                n_bins = 10L)
cal_nonwhite <- civic_calibrate(m_logit, subset(test, race_grp == "Non-White"),
                                outcome = "income", positive = ">50K",
                                n_bins = 10L)
cat(sprintf("ECE (White): %.3f | ECE (Non-White): %.3f\n",
            cal_white$ece, cal_nonwhite$ece))

cal_race_df <- rbind(bins_to_df(cal_white, "White"),
                     bins_to_df(cal_nonwhite, "Non-White"))

p_cal_by_race <- ggplot(cal_race_df,
                        aes(x = mean_pred, y = obs_freq, color = group)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2) +
  scale_color_manual(values = c(White = "#2c7fb8", `Non-White` = "#d95f0e")) +
  labs(title    = "Per-group calibration: White vs Non-White",
       subtitle = sprintf("ECE (White) = %.3f | ECE (Non-White) = %.3f",
                          cal_white$ece, cal_nonwhite$ece),
       x = "Mean predicted probability", y = "Empirical positive rate",
       color = "Race group") +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  theme_minimal(base_size = 12)
save_fig(p_cal_by_race, "extra_calibration_by_race")

## 15.3 Per-group TPR/FPR across thresholds (sex) 
thresholds_seq <- seq(0.10, 0.90, by = 0.05)

sweep_group <- function(data_subset, label) {
  yp <- predict(m_logit, data_subset, type = "prob")[, ">50K"]
  yt <- data_subset$income
  out <- lapply(thresholds_seq, function(th) {
    pred <- factor(ifelse(yp >= th, ">50K", "<=50K"), levels = levels(yt))
    tp <- sum(pred == ">50K" & yt == ">50K")
    fn <- sum(pred == "<=50K" & yt == ">50K")
    fp <- sum(pred == ">50K" & yt == "<=50K")
    tn <- sum(pred == "<=50K" & yt == "<=50K")
    data.frame(threshold = th, group = label,
               tpr = tp / (tp + fn), fpr = fp / (fp + tn))
  })
  do.call(rbind, out)
}
sweep_sex <- rbind(
  sweep_group(subset(test, sex == "Male"),   "Male"),
  sweep_group(subset(test, sex == "Female"), "Female")
)

print(sweep_sex)

p_sweep_tpr <- ggplot(sweep_sex, aes(x = threshold, y = tpr, color = group)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.8) +
  scale_color_manual(values = c(Male = "#2c7fb8", Female = "#d95f0e")) +
  labs(title = "Per-group TPR across decision thresholds",
       x = "Decision threshold", y = "True positive rate", color = "Sex") +
  theme_minimal(base_size = 12)
save_fig(p_sweep_tpr, "extra_threshold_tpr_by_sex")

p_sweep_fpr <- ggplot(sweep_sex, aes(x = threshold, y = fpr, color = group)) +
  geom_line(linewidth = 0.9) + geom_point(size = 1.8) +
  scale_color_manual(values = c(Male = "#2c7fb8", Female = "#d95f0e")) +
  labs(title = "Per-group FPR across decision thresholds",
       x = "Decision threshold", y = "False positive rate", color = "Sex") +
  theme_minimal(base_size = 12)
save_fig(p_sweep_fpr, "extra_threshold_fpr_by_sex")

## 15.4 Equalized-odds gap as a function of threshold 
eo_gap_df <- merge(
  sweep_sex[sweep_sex$group == "Male",   c("threshold", "tpr", "fpr")],
  sweep_sex[sweep_sex$group == "Female", c("threshold", "tpr", "fpr")],
  by = "threshold", suffixes = c("_m", "_f")
)

eo_gap_df$eo_gap <- pmax(
  abs(eo_gap_df$tpr_m - eo_gap_df$tpr_f),
  abs(eo_gap_df$fpr_m - eo_gap_df$fpr_f)
)

p_eo_gap <- ggplot(eo_gap_df, aes(x = threshold, y = eo_gap)) +
  geom_line(linewidth = 1, color = "#7a0177") +
  geom_point(size = 2, color = "#7a0177") +
  labs(title    = "Equalized-odds gap (sex) across decision thresholds",
       subtitle = "EO gap = max(|TPR_male - TPR_female|, |FPR_male - FPR_female|)",
       x = "Decision threshold", y = "EO gap") +
  theme_minimal(base_size = 12)
save_fig(p_eo_gap, "extra_eo_gap_vs_threshold")

print(eo_gap_df)

## 15.5 Distribution of predicted probabilities by sex 
prob_sex_df <- data.frame(prob = y_prob_test, sex = test$sex)
p_density_sex <- ggplot(prob_sex_df, aes(x = prob, fill = sex)) +
  geom_density(alpha = 0.5) +
  scale_fill_manual(values = c(Male = "#2c7fb8", Female = "#d95f0e")) +
  labs(title = "Distribution of predicted probabilities by sex",
       x = "Predicted probability of income > $50K", y = "Density",
       fill = "Sex") +
  theme_minimal(base_size = 12)
save_fig(p_density_sex, "extra_prob_density_by_sex")

## 15.6 Distribution of predicted probabilities by race group 
prob_race_df <- data.frame(prob = y_prob_test, race_grp = test$race_grp)
p_density_race <- ggplot(prob_race_df, aes(x = prob, fill = race_grp)) +
  geom_density(alpha = 0.5) +
  scale_fill_manual(values = c(White = "#2c7fb8", `Non-White` = "#d95f0e")) +
  labs(title = "Distribution of predicted probabilities by race group",
       x = "Predicted probability of income > $50K", y = "Density",
       fill = "Race group") +
  theme_minimal(base_size = 12)
save_fig(p_density_race, "extra_prob_density_by_race")

## 15.7 Marital status x sex (proxy mechanism, see Sec. 9)
marital_sex_tab <- as.data.frame(
  prop.table(table(train$marital_status, train$sex), margin = 2)
)
names(marital_sex_tab) <- c("marital_status", "sex", "proportion")

p_marital_sex <- ggplot(marital_sex_tab,
                        aes(x = reorder(marital_status, proportion),
                            y = proportion, fill = sex)) +
  geom_col(position = "dodge") +
  coord_flip() +
  scale_fill_manual(values = c(Male = "#2c7fb8", Female = "#d95f0e")) +
  labs(title    = "Marital status distribution by sex (training data)",
       subtitle = "Illustrates the proxy mechanism behind the TPR gap",
       x = NULL, y = "Proportion within sex", fill = "Sex") +
  theme_minimal(base_size = 12)
save_fig(p_marital_sex, "extra_marital_status_by_sex", w = 6, h = 4.5)

## 15.8 Heatmap: high-income base rate by sex x race 
base_rate_tab <- aggregate(income == ">50K" ~ sex + race_grp, data = adult,
                           FUN = mean)
names(base_rate_tab)[3] <- "rate_high_income"

p_heatmap <- ggplot(base_rate_tab,
                    aes(x = race_grp, y = sex, fill = rate_high_income)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.1f%%", 100 * rate_high_income)),
            color = "white", fontface = "bold") +
  scale_fill_gradient(low = "#fee8c8", high = "#7a0177") +
  labs(title = "High-income base rate by sex x race group",
       x = "Race group", y = "Sex", fill = "% income > $50K") +
  theme_minimal(base_size = 12)
save_fig(p_heatmap, "extra_base_rate_heatmap")

cat("\nExtra figures saved as PNG (fig_extra_*.png).\n")

## 16. Matriz de confusão — Logistic regression (threshold padrão 0.5)
y_pred_logit <- predict(m_logit, test, type = "class")  # threshold=0.5, igual ao resto da auditoria

p_confusion <- civic_plot_confusion(
  test$income, y_pred_logit,
  title = "Confusion matrix — Logistic regression (threshold = 0.5)"
)
save_fig(p_confusion, "confusion_logit")

## 17. Civic dashboard — painel 2x2 (importance + fairness + confusion + performance)
if (!requireNamespace("gridExtra", quietly = TRUE))
  install.packages("gridExtra", quiet = TRUE)

png("fig_dashboard_logit.png", width = 10, height = 8, units = "in", res = 300)
civic_dashboard(
  m_logit, test,
  outcome   = "income",
  protected = "sex",
  positive  = ">50K",
  title     = "Civic Dashboard — Logistic Regression (Adult Census Income)",
  analyst   = "Julia Soares de Souza"
)
dev.off()

cat("\nConfusion matrix and dashboard figures saved.\n")
