# ============================================================
# Simulation Data Analysis
# 288 scenarios
# 3-class imbalance handling methods
# 12 machine learning classifiers
# 10368 rows
# ============================================================

RESULTS_FILES <- c(
  "results_summary_v3_joined.csv"
)



ALPHA <- 0.05
METRICS <- c("AUC_ROC", "Recall", "F1", "Specificity", "GMean", "MCC")
# Recall is the primary performance metric. Each metric has its
# own confirmatory family: the three method pairs.
PRIMARY_METRIC <- "Recall"
METHODS <- c("SMOTE-NC", "CostSensitive", "CTGAN")
CLASSIFIERS <- c(
  "LR", "RF", "XGB", "GB", "MLP", "SVM", "DT", "KNN", "NB", "ET", "LDA",
  "SoftVoting(LR+RF+XGB)"
)

ROOT <- "d:/MSc_Thesis/Simulation_code"
setwd(ROOT)

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(patchwork)  
})

# Sum-to-zero contrasts make the Type III tests of main effects
# and interactions independent of which level is the reference.
options(contrasts = c("contr.sum", "contr.poly"))
# The reference grid is the full balanced design (288 x 36).
# Pairwise tests use asymptotic references. Each model has one row
# per cell, so a t reference would not change the reported contrasts.
# The ANOVA table still uses Satterthwaite degrees of freedom.
emm_options(rg.limit = 20000, msg.interaction = FALSE)

method_cols <- c(
  "SMOTE-NC" = "#0072B2",
  "CostSensitive" = "#D55E00",
  "CTGAN" = "#009E73"
)
theme_set(
  theme_bw(base_size = 12) +
    theme(legend.position = "bottom")
)

theme_manuscript <- theme_classic(base_size = 11) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", size = 12, hjust = 0),
    panel.grid = element_blank(),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold")
  )

resolve_path <- function(f) {
  if (file.exists(f)) {
    return(normalizePath(f, winslash = "/"))
  }
  alt <- file.path(ROOT, f)
  if (file.exists(alt)) {
    return(normalizePath(alt, winslash = "/"))
  }
  stop("Results file not found: ", f)
}

save_fig <- function(plot, name, w = 8, h = 5.5) {
  ggsave(
    file.path(OUT_FIG, name),
    plot,
    width = w,
    height = h,
    dpi = 150
  )
}

# Manuscript figures are saved at 300 dpi, and both as PNG
# (for drafting/Word) and PDF (for LaTeX submission), into a
# dedicated subfolder so they are never confused with diagnostics.
save_fig_ms <- function(plot, name, w = 8, h = 5.5) {
  ggsave(file.path(OUT_FIG_MS, paste0(name, ".png")), plot,
         width = w, height = h, dpi = 300, bg = "white")
  ggsave(file.path(OUT_FIG_MS, paste0(name, ".pdf")), plot,
         width = w, height = h, bg = "white")
}

# Minimal, dependency-free LaTeX export (booktabs style). Used
# for every manuscript table below; the CSV written alongside
# each table is a machine-readable backup, not the deliverable.
write_latex_table <- function(df, caption, label, path) {
  cols <- names(df)
  lines <- c(
    "\\begin{table}[H]",
    "\\centering",
    paste0("\\caption{", caption, "}"),
    paste0("\\label{", label, "}"),
    paste0("\\begin{tabular}{", paste(rep("l", length(cols)), collapse = ""), "}"),
    "\\toprule",
    paste(cols, collapse = " & ") |> paste0(" \\\\"),
    "\\midrule"
  )
  for (i in seq_len(nrow(df))) {
    lines <- c(lines, paste(df[i, ], collapse = " & ") |> paste0(" \\\\"))
  }
  lines <- c(lines, "\\bottomrule", "\\end{tabular}", "\\end{table}")
  writeLines(lines, path)
}

# ------------------------------------------------------------
# 1. Load
# ------------------------------------------------------------
paths <- vapply(RESULTS_FILES, resolve_path, character(1))
raw <- bind_rows(lapply(paths, function(p) {
  d <- read_csv(
    p,
    show_col_types = FALSE,
    col_types = cols(ir_label = col_character())
  )
  d$source_file <- basename(p)
  d
}))

need <- c(
  "scenario_id", "ir_label", "n_total", "k_cat", "p_percent",
  "method", "classifier", "n_mc_iterations",
  paste0(METRICS, "_mean"), paste0(METRICS, "_sd")
)
missing_cols <- setdiff(need, names(raw))
if (length(missing_cols)) {
  stop("Missing columns: ", paste(missing_cols, collapse = ", "))
}
if (!setequal(unique(raw$method), METHODS)) {
  stop("Unexpected methods: ", paste(sort(unique(raw$method)), collapse = ", "))
}
if (!setequal(unique(raw$classifier), CLASSIFIERS)) {
  stop(
    "Unexpected classifiers: ",
    paste(sort(unique(raw$classifier)), collapse = ", ")
  )
}

n_mc_values <- sort(unique(raw$n_mc_iterations))
if (length(n_mc_values) != 1) {
  stop(
    "n_mc_iterations takes more than one value (",
    paste(n_mc_values, collapse = ", "),
    "). Do not stack the pilot file with the 200-iteration files."
  )
}
n_mc <- n_mc_values[[1]]
if (anyDuplicated(raw[c("scenario_id", "method", "classifier")])) {
  stop("Duplicate scenario x method x classifier rows.")
}

raw <- raw %>%
  mutate(
    ir_num = as.integer(sub("^1:0*", "", as.character(ir_label))),
    method = factor(method, levels = METHODS),
    classifier = factor(classifier, levels = CLASSIFIERS),
    scenario_id = factor(scenario_id)
  )

ir_levels <- sort(unique(raw$ir_num))
n_levels <- sort(unique(raw$n_total))
k_levels <- sort(unique(raw$k_cat))
p_lookup <- raw %>%
  group_by(k_cat) %>%
  summarise(p_percent = median(p_percent), .groups = "drop")

raw <- raw %>%
  mutate(
    ir_f = factor(ir_num, levels = ir_levels, labels = paste0("1:", ir_levels)),
    n_f = factor(n_total, levels = n_levels, labels = paste0("N=", n_levels)),
    p_f = factor(
      k_cat,
      levels = k_levels,
      labels = sprintf("%.1f%%", p_lookup$p_percent[match(k_levels, p_lookup$k_cat)])
    )
  )

cell_n <- raw %>% count(scenario_id, name = "n_cells")
expected_cells <- length(METHODS) * length(CLASSIFIERS)
if (any(cell_n$n_cells != expected_cells)) {
  stop(
    "Every scenario must contain all ", expected_cells,
    " method x classifier cells before this script is run."
  )
}

# MCSE of the iteration-mean. R is read from the file, so the
# same line is correct for the pilot (R = 2) and the full run.
for (metric in METRICS) {
  raw[[paste0(metric, "_mcse")]] <- raw[[paste0(metric, "_sd")]] / sqrt(n_mc)
}

RUN_TAG <- paste0("mc", n_mc)
OUT_TAB <- file.path(ROOT, "analysis_output", RUN_TAG, "tables")
OUT_FIG <- file.path(ROOT, "analysis_output", RUN_TAG, "figures")
# Separate folders for manuscript-ready outputs, kept apart from
# the diagnostic tables/figures above.
OUT_TAB_MS <- file.path(ROOT, "analysis_output", RUN_TAG, "manuscript_tables")
OUT_FIG_MS <- file.path(ROOT, "analysis_output", RUN_TAG, "manuscript_figures")
dir.create(OUT_TAB, recursive = TRUE, showWarnings = FALSE)
dir.create(OUT_FIG, recursive = TRUE, showWarnings = FALSE)
dir.create(OUT_TAB_MS, recursive = TRUE, showWarnings = FALSE)
dir.create(OUT_FIG_MS, recursive = TRUE, showWarnings = FALSE)

long <- raw %>%
  pivot_longer(
    cols = matches("_(mean|sd|mcse)$"),
    names_to = c("metric", "stat"),
    names_pattern = "(.+)_(mean|sd|mcse)$"
  ) %>%
  pivot_wider(names_from = stat, values_from = value) %>%
  filter(metric %in% METRICS) %>%
  mutate(metric = factor(metric, levels = METRICS)) %>%
  rename(cell_mean = mean)

message(
  "Loaded ", nrow(raw), " cells, ",
  nlevels(raw$scenario_id), " scenarios, R = ", n_mc, "."
)

# ------------------------------------------------------------
# 2. Exploratory summaries, then the four figures.
# ------------------------------------------------------------
boundary_tbl <- long %>%
  group_by(metric, method, classifier) %>%
  summarise(
    n = n(),
    mean = mean(cell_mean),
    median = median(cell_mean),
    pct_exact_0 = 100 * mean(cell_mean == 0),
    pct_exact_1 = 100 * mean(cell_mean == 1),
    pct_near_0 = 100 * mean(cell_mean < 0.01),
    median_sd = median(sd),
    median_mcse = median(mcse),
    .groups = "drop"
  )
write_csv(boundary_tbl, file.path(OUT_TAB, "eda_boundary_by_cell.csv"))

by_method <- long %>%
  group_by(metric, method) %>%
  summarise(
    n_cells = n(),
    mean = mean(cell_mean),
    sd_across_cells = sd(cell_mean),
    median = median(cell_mean),
    q25 = as.numeric(quantile(cell_mean, 0.25)),
    q75 = as.numeric(quantile(cell_mean, 0.75)),
    pct_exact_0 = 100 * mean(cell_mean == 0),
    pct_exact_1 = 100 * mean(cell_mean == 1),
    median_mc_sd = median(sd),
    median_mcse = median(mcse),
    .groups = "drop"
  )
write_csv(by_method, file.path(OUT_TAB, "eda_by_method.csv"))

skew_one <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 3 || sd(x) == 0) return(NA_real_)
  mean((x - mean(x))^3) / sd(x)^3
}
diag_tbl <- long %>%
  group_by(metric) %>%
  summarise(
    n = n(),
    min = min(cell_mean),
    max = max(cell_mean),
    mean = mean(cell_mean),
    sd = sd(cell_mean),
    skewness = skew_one(cell_mean),
    pct_exact_0 = 100 * mean(cell_mean == 0),
    pct_exact_1 = 100 * mean(cell_mean == 1),
    pct_outside_0_1 = 100 * mean(cell_mean < 0 | cell_mean > 1),
    .groups = "drop"
  )
write_csv(diag_tbl, file.path(OUT_TAB, "eda_metric_diagnostics.csv"))

# ------------------------------------------------------------
# 2b. EXPLORATORY FIGURES
#    Figure 1. Violin and box: one panel per metric, method on the axis.
#    Figure 2. Lines: Recall against the ordered imbalance ratio.
#    Figure 3. Faceted lines: the same Recall lines at each sample size.
#    Figure 4. Lines: Recall against the ordered categorical proportion.
# ------------------------------------------------------------

metric_labels <- c(
  AUC_ROC = "AUC-ROC",
  Recall = "Recall",
  F1 = "F1",
  Specificity = "Specificity",
  GMean = "G-mean",
  MCC = "MCC"
)

fig1_data <- long %>%
  mutate(metric_label = factor(metric, levels = METRICS, labels = metric_labels))

fig1_metric_violins <- ggplot(
  fig1_data,
  aes(x = method, y = cell_mean, fill = method)
) +
  geom_violin(colour = "grey30", linewidth = 0.25, scale = "width") +
  geom_boxplot(
    width = 0.12,
    fill = "white",
    outlier.shape = NA,
    linewidth = 0.35
  ) +
  scale_fill_manual(values = method_cols) +
  facet_wrap(~ metric_label, scales = "free_y", nrow = 2) +
  labs(x = NULL, y = "Scenario-level mean", fill = NULL) +
  theme_manuscript +
  theme(
    legend.position = "none",
    axis.text.x = element_text(angle = 30, hjust = 1)
  )

save_fig_ms(fig1_metric_violins, "Figure1_metric_violins", w = 10, h = 7)
# Caption:
# Distribution of the scenario-level mean for each metric, by imbalance-handling
# method. Violin width is density. The inner box shows the median and the
# interquartile range. Each panel has its own vertical scale.

recall <- long %>% filter(metric == PRIMARY_METRIC)

fig2_data <- recall %>%
  group_by(method, ir_f) %>%
  summarise(mean_val = mean(cell_mean), .groups = "drop")

fig2_recall_by_ir <- ggplot(
  fig2_data,
  aes(x = ir_f, y = mean_val, colour = method, group = method)
) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 2) +
  scale_colour_manual(values = method_cols) +
  labs(x = "Imbalance ratio", y = "Mean Recall", colour = NULL) +
  theme_manuscript

save_fig_ms(fig2_recall_by_ir, "Figure2_recall_by_ir", w = 7.2, h = 4.4)
# Caption:
# Mean Recall by imbalance-handling method at each imbalance ratio.
# Each point averages over sample size, categorical proportion, and classifier.

fig3_data <- recall %>%
  group_by(method, ir_f, n_f) %>%
  summarise(mean_val = mean(cell_mean), .groups = "drop")

fig3_recall_by_ir_n <- ggplot(
  fig3_data,
  aes(x = ir_f, y = mean_val, colour = method, group = method)
) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 1.5) +
  scale_colour_manual(values = method_cols) +
  facet_wrap(~ n_f, nrow = 2) +
  labs(x = "Imbalance ratio", y = "Mean Recall", colour = NULL) +
  theme_manuscript +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

save_fig_ms(fig3_recall_by_ir_n, "Figure3_recall_by_ir_and_n", w = 10, h = 6.2)
# Caption:
# Mean Recall by imbalance-handling method at each imbalance ratio,
# within sample size. Each point averages over the categorical proportion
# and the classifier.

fig4_data <- recall %>%
  group_by(method, p_f) %>%
  summarise(mean_val = mean(cell_mean), .groups = "drop")

fig4_recall_by_p <- ggplot(
  fig4_data,
  aes(x = p_f, y = mean_val, colour = method, group = method)
) +
  geom_line(linewidth = 0.7) +
  geom_point(size = 2) +
  scale_colour_manual(values = method_cols) +
  labs(
    x = "Proportion of categorical predictors",
    y = "Mean Recall",
    colour = NULL
  ) +
  theme_manuscript

save_fig_ms(fig4_recall_by_p, "Figure4_recall_by_p", w = 7.2, h = 4.4)
# Caption:
# Mean Recall by imbalance-handling method at each proportion of categorical
# predictors. Each point averages over imbalance ratio, sample size, and classifier.

## ---- Table 1: formatted mean (SD) summary, all six metrics ---
table1_formatted <- long %>%
  group_by(metric, method) %>%
  summarise(cell = sprintf("%.3f (%.3f)", mean(cell_mean), sd(cell_mean)), .groups = "drop") %>%
  pivot_wider(names_from = method, values_from = cell) %>%
  rename(Metric = metric)

write_latex_table(
  table1_formatted,
  caption = "Mean (SD) of each performance metric by imbalance-handling method, across all 288 simulation scenarios and 12 classifiers.",
  label = "tab:metric_summary",
  path = file.path(OUT_TAB_MS, "Table1_metric_summary.tex")
)
write_csv(table1_formatted, file.path(OUT_TAB_MS, "Table1_metric_summary.csv"))  # machine-readable backup only

message("Manuscript figures and tables written to: ", OUT_FIG_MS, " and ", OUT_TAB_MS)

# ------------------------------------------------------------
# 3. Primary analysis: matched method differences
#    Same scenario and same classifier. Positive delta means
#    the first method has the higher scenario-level mean.
# ------------------------------------------------------------
options(width = 200, pillar.print_max = Inf)

show_tbl <- function(df, title) {
  cat("\n", strrep("-", 78), "\n", title, "\n", strrep("-", 78), "\n", sep = "")
  print(as.data.frame(df), row.names = FALSE, digits = 4)
}

pair_list <- list(
  c("CostSensitive", "SMOTE-NC"),
  c("CTGAN", "SMOTE-NC"),
  c("CostSensitive", "CTGAN")
)

cat("\n", strrep("=", 78), "\n",
    "3. PRIMARY ANALYSIS: matched comparisons of the imbalance-handling methods\n",
    "   Scenarios: ", nlevels(raw$scenario_id), " | classifiers: ", length(CLASSIFIERS),
    " | Monte Carlo iterations: ", n_mc, " | primary metric: ", PRIMARY_METRIC, "\n",
    strrep("=", 78), "\n", sep = "")

# ---- 3a. Mean performance of each method -------------------
# mean_perf: mean of the scenario-level means over all
#   288 scenarios x 12 classifiers.
# sd_across_cells: spread of those means across conditions.
# mean_mc_sd: average SD across the 200 iterations (stability).
# mean_mcse: average Monte Carlo SE of a cell mean (precision).
method_perf <- long %>%
  group_by(metric, method) %>%
  summarise(
    n_cells = n(),
    mean_perf = mean(cell_mean),
    sd_across_cells = sd(cell_mean),
    mean_mc_sd = mean(sd),
    mean_mcse = mean(mcse),
    max_mcse = max(mcse),
    .groups = "drop"
  )
show_tbl(method_perf, "3a. Mean performance of each method (all metrics)")
write_csv(method_perf, file.path(OUT_TAB, "primary_method_performance.csv"))

# ---- 3b. Matched differences -------------------------------
matched_long <- function(metric_name) {
  wide <- long %>%
    filter(metric == metric_name) %>%
    select(scenario_id, ir_f, n_f, p_f, classifier, method, cell_mean, mcse) %>%
    pivot_wider(
      names_from = method,
      values_from = c(cell_mean, mcse),
      names_sep = "__"
    )
  bind_rows(lapply(pair_list, function(pm) {
    a <- pm[[1]]
    b <- pm[[2]]
    wide %>%
      transmute(
        metric = metric_name,
        scenario_id, ir_f, n_f, p_f, classifier,
        method_1 = a,
        method_2 = b,
        delta = .data[[paste0("cell_mean__", a)]] - .data[[paste0("cell_mean__", b)]],
        mcse_1 = .data[[paste0("mcse__", a)]],
        mcse_2 = .data[[paste0("mcse__", b)]]
      )
  }))
}

matched <- bind_rows(lapply(METRICS, matched_long)) %>%
  mutate(metric = factor(metric, levels = METRICS))

# prop_method1_higher / prop_method2_higher / prop_tie show how
# consistent the direction of the difference is.
summarise_delta <- function(dat) {
  dat %>%
    summarise(
      n_blocks = n(),
      mean_delta = mean(delta),
      sd_delta = sd(delta),
      se_mean_delta = sd(delta) / sqrt(n()),
      median_delta = median(delta),
      q25_delta = as.numeric(quantile(delta, 0.25)),
      q75_delta = as.numeric(quantile(delta, 0.75)),
      prop_method1_higher = mean(delta > 0),
      prop_method2_higher = mean(delta < 0),
      prop_tie = mean(delta == 0),
      median_mcse_1 = median(mcse_1),
      median_mcse_2 = median(mcse_2),
      .groups = "drop"
    )
}

matched_overall <- matched %>%
  group_by(metric, method_1, method_2) %>%
  summarise_delta()
show_tbl(matched_overall, "3b. Matched differences, overall (all metrics; blocks = scenario x classifier)")
write_csv(matched_overall, file.path(OUT_TAB, "primary_matched_overall.csv"))

# ---- 3c. Matched differences by each factor ----------------
by_factor_list <- list(
  classifier = "classifier",
  IR = "ir_f",
  N = "n_f",
  P = "p_f"
)
for (fname in names(by_factor_list)) {
  v <- by_factor_list[[fname]]
  tab <- matched %>%
    group_by(metric, .data[[v]], method_1, method_2) %>%
    summarise_delta()
  show_tbl(
    tab %>% filter(metric == PRIMARY_METRIC) %>%
      select(all_of(v), method_1, method_2, n_blocks, mean_delta, sd_delta,
             median_delta, prop_method1_higher, prop_method2_higher),
    paste0("3c. Matched differences by ", fname, " (", PRIMARY_METRIC, ")")
  )
  write_csv(tab, file.path(OUT_TAB, paste0("primary_matched_by_", fname, ".csv")))
}

# ---- 3d. Best method under each combination ----------------
# For every combination, average the cell means of each method
# over everything not in the combination (classifiers and the
# remaining factors), then rank the three methods.
# lead = best mean minus runner-up mean.
best_by <- function(vars) {
  long %>%
    group_by(metric, across(all_of(vars)), method) %>%
    summarise(mean_perf = mean(cell_mean), .groups = "drop") %>%
    group_by(metric, across(all_of(vars))) %>%
    arrange(desc(mean_perf), .by_group = TRUE) %>%
    summarise(
      best_method = as.character(method[1]),
      best_mean = mean_perf[1],
      runner_up = as.character(method[2]),
      runner_up_mean = mean_perf[2],
      worst_method = as.character(method[3]),
      worst_mean = mean_perf[3],
      lead = mean_perf[1] - mean_perf[2],
      tie = abs(mean_perf[1] - mean_perf[2]) < 1e-12,
      .groups = "drop"
    )
}

combos <- list(
  IR = "ir_f",
  N = "n_f",
  P = "p_f",
  IR_x_N = c("ir_f", "n_f"),
  IR_x_P = c("ir_f", "p_f"),
  N_x_P = c("n_f", "p_f"),
  IR_x_N_x_P = c("ir_f", "n_f", "p_f")
)
best_tabs <- list()
for (cname in names(combos)) {
  tab <- best_by(combos[[cname]])
  best_tabs[[cname]] <- tab
  if (cname != "IR_x_N_x_P") {
    show_tbl(
      tab %>% filter(metric == PRIMARY_METRIC) %>% select(-metric),
      paste0("3d. Best method by ", gsub("_x_", " x ", cname), " (", PRIMARY_METRIC, ")")
    )
  }
  write_csv(tab, file.path(OUT_TAB, paste0("primary_best_method_by_", cname, ".csv")))
}

# The IR x N x P table has 288 rows per metric, so the console
# shows it as one IR x N grid for each P level:
# best method (lead over the runner-up).
abbr <- c("SMOTE-NC" = "SMOTE", "CostSensitive" = "Cost", "CTGAN" = "CTGAN")
grid_tab <- best_tabs[["IR_x_N_x_P"]] %>%
  filter(metric == PRIMARY_METRIC) %>%
  mutate(cell = ifelse(tie, "tie", sprintf("%s (+%.3f)", abbr[best_method], lead)))
cat("\n", strrep("-", 78), "\n",
    "3d. Best method in every scenario (IR x N x P), ", PRIMARY_METRIC,
    "\n    Cell = best method (lead over the runner-up). Rows = IR, columns = N.\n",
    "    SMOTE = SMOTE-NC, Cost = CostSensitive.\n",
    strrep("-", 78), "\n", sep = "")
for (pl in levels(raw$p_f)) {
  cat("\nCategorical predictors =", pl, "\n")
  g <- grid_tab %>%
    filter(p_f == pl) %>%
    select(ir_f, n_f, cell) %>%
    pivot_wider(names_from = n_f, values_from = cell) %>%
    arrange(ir_f)
  print(as.data.frame(g), row.names = FALSE)
}

# How often each method is best across the 288 scenarios.
win_counts <- best_tabs[["IR_x_N_x_P"]] %>%
  filter(!tie) %>%
  count(metric, best_method, name = "n_scenarios_best") %>%
  complete(metric, best_method = METHODS, fill = list(n_scenarios_best = 0)) %>%
  group_by(metric) %>%
  mutate(
    n_scenarios = nlevels(raw$scenario_id),
    pct_scenarios_best = 100 * n_scenarios_best / n_scenarios
  ) %>%
  ungroup() %>%
  left_join(
    best_tabs[["IR_x_N_x_P"]] %>% group_by(metric) %>%
      summarise(n_ties = sum(tie), .groups = "drop"),
    by = "metric"
  ) %>%
  arrange(metric, desc(n_scenarios_best))
show_tbl(win_counts, "3d. Number of scenarios (of 288) in which each method is best (all metrics)")
write_csv(win_counts, file.path(OUT_TAB, "primary_scenario_win_counts.csv"))

# Same count split by each factor level (primary metric), so you
# can see where the winner changes.
for (fname in c("IR", "N", "P")) {
  v <- by_factor_list[[fname]]
  tab <- best_tabs[["IR_x_N_x_P"]] %>%
    filter(metric == PRIMARY_METRIC, !tie) %>%
    count(.data[[v]], best_method) %>%
    complete(.data[[v]], best_method = METHODS, fill = list(n = 0)) %>%
    pivot_wider(names_from = best_method, values_from = n)
  show_tbl(tab, paste0("3d. Scenarios won by each method within each ", fname, " level (", PRIMARY_METRIC, ")"))
  write_csv(tab, file.path(OUT_TAB, paste0("primary_win_counts_by_", fname, "_", PRIMARY_METRIC, ".csv")))
}

# ---- 3e. Figures -------------------------------------------
p_delta <- matched %>%
  filter(metric == PRIMARY_METRIC) %>%
  mutate(pair = paste(method_1, "minus", method_2)) %>%
  ggplot(aes(x = classifier, y = delta, fill = pair)) +
  geom_boxplot(outlier.alpha = 0.2, linewidth = 0.3) +
  geom_hline(yintercept = 0, linewidth = 0.3) +
  scale_x_discrete(labels = c("SoftVoting(LR+RF+XGB)" = "SoftVoting\n(LR+RF+XGB)")) +
  labs(
    x = NULL, y = "Matched difference in Recall", fill = NULL
  ) +
  theme_manuscript +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
print(p_delta)
save_fig_ms(p_delta, "Figure5_recall_matched_diff_by_classifier", w = 10, h = 5.5)

# Best-method map for every metric: one tile per scenario,
# colour = best method, label = lead over the runner-up.
for (m in METRICS) {
  map_df <- best_tabs[["IR_x_N_x_P"]] %>%
    filter(metric == m) %>%
    mutate(best_method = factor(ifelse(tie, "Tie", best_method), levels = c(METHODS, "Tie")))
  p_map <- ggplot(map_df, aes(x = n_f, y = ir_f, fill = best_method)) +
    geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.3f", lead)), size = 2.3) +
    facet_wrap(~ p_f, nrow = 2, labeller = labeller(p_f = function(x) paste("Categorical:", x))) +
    scale_fill_manual(values = c(method_cols, Tie = "grey80"), drop = FALSE, name = "Best method") +
    labs(
      title = paste("Best method in each scenario:", m),
      subtitle = "Mean over the 12 classifiers. Label = lead over the second-best method.",
      x = "Sample size", y = "Imbalance ratio"
    ) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  print(p_map)
  save_fig(p_map, paste0("primary_best_method_map_", m, ".pdf"), w = 11, h = 7)
}

cat("\nSection 3 finished. Tables:", OUT_TAB, "\nFigures:", OUT_FIG, "\n")


# ------------------------------------------------------------
# 4. Secondary analysis
#    Step 1: distribution of each outcome before any model is fitted.
#    Looks for exact 0s and 1s, values near the bounds, skewness,
#    and where (method, classifier) the boundary values sit.
# ------------------------------------------------------------
skew_k <- function(x) {
  x <- x[is.finite(x)]
  m <- mean(x); s <- sd(x)
  c(skewness = mean((x - m)^3) / s^3, excess_kurtosis = mean((x - m)^4) / s^4 - 3)
}

outcome_check <- long %>%
  group_by(metric) %>%
  summarise(
    n = n(),
    min = min(cell_mean),
    max = max(cell_mean),
    mean = mean(cell_mean),
    median = median(cell_mean),
    sd = sd(cell_mean),
    skewness = skew_k(cell_mean)[["skewness"]],
    excess_kurtosis = skew_k(cell_mean)[["excess_kurtosis"]],
    n_exact_0 = sum(cell_mean == 0),
    n_exact_1 = sum(cell_mean == 1),
    pct_below_0.01 = 100 * mean(cell_mean < 0.01),
    pct_above_0.99 = 100 * mean(cell_mean > 0.99),
    n_negative = sum(cell_mean < 0),
    .groups = "drop"
  )
cat("\n================ STEP 1: outcome distribution by metric ================\n")
print(as.data.frame(outcome_check), row.names = FALSE, digits = 4)
write_csv(outcome_check, file.path(OUT_TAB, "step1_outcome_check.csv"))

# Where are the exact 0s and 1s? Only method x classifier cells
# that contain at least one are shown.
boundary_cells <- long %>%
  group_by(metric, method, classifier) %>%
  summarise(
    n = n(),
    n_exact_0 = sum(cell_mean == 0),
    n_exact_1 = sum(cell_mean == 1),
    n_below_0.01 = sum(cell_mean < 0.01),
    .groups = "drop"
  ) %>%
  filter(n_exact_0 > 0 | n_exact_1 > 0 | n_below_0.01 > 0) %>%
  arrange(metric, desc(n_exact_0 + n_exact_1 + n_below_0.01))
cat("\n================ STEP 1: method x classifier cells with boundary values ================\n")
if (nrow(boundary_cells)) {
  print(as.data.frame(boundary_cells), row.names = FALSE)
} else {
  cat("No exact 0s, exact 1s, or values below 0.01 in any metric.\n")
}
write_csv(boundary_cells, file.path(OUT_TAB, "step1_boundary_cells.csv"))


# ------------------------------------------------------------
# 4. Step 2: raw-scale linear mixed model for each metric,
#    diagnostics only (no tests, no contrasts yet).
#    value ~ method*IR + method*N + method*P + method*classifier
#            + (1 | scenario)
# ------------------------------------------------------------
lmm_formula <- value ~ method * ir_f + method * n_f + method * p_f +
  method * classifier + (1 | scenario_id)

skew_k <- function(x) {
  x <- x[is.finite(x)]
  m <- mean(x); s <- sd(x)
  c(skewness = mean((x - m)^3) / s^3, excess_kurtosis = mean((x - m)^4) / s^4 - 3)
}

raw_fits <- list()
fit_rows <- list()
group_rows <- list()
cellres_rows <- list()

for (metric_name in METRICS) {
  cat("\n================ STEP 2:", metric_name, "| raw-scale LMM ================\n")
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(value = cell_mean, method, ir_f, n_f, p_f, classifier, scenario_id)
  
  # Fit and keep any warnings (convergence, singular fit).
  warn_msgs <- character(0)
  fit <- withCallingHandlers(
    lmer(lmm_formula, data = dat, REML = TRUE,
         control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
    warning = function(w) {
      warn_msgs <<- c(warn_msgs, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      warn_msgs <<- c(warn_msgs, trimws(conditionMessage(m)))
      invokeRestart("muffleMessage")
    }
  )
  raw_fits[[metric_name]] <- fit
  dat$fitted <- fitted(fit)
  dat$resid <- residuals(fit)
  
  vc <- as.data.frame(VarCorr(fit))
  var_scen <- vc$vcov[vc$grp == "scenario_id"]
  var_res <- vc$vcov[vc$grp == "Residual"]
  re <- ranef(fit)$scenario_id[, 1]
  rs <- skew_k(dat$resid)
  rr <- skew_k(re)
  
  fit_row <- data.frame(
    metric = metric_name,
    n_obs = nrow(dat),
    singular = isSingular(fit, tol = 1e-4),
    warnings = if (length(warn_msgs)) paste(unique(warn_msgs), collapse = " | ") else "none",
    sd_scenario = sqrt(var_scen),
    sd_residual = sqrt(var_res),
    icc_scenario = var_scen / (var_scen + var_res),
    resid_skewness = rs[["skewness"]],
    resid_excess_kurtosis = rs[["excess_kurtosis"]],
    ranef_skewness = rr[["skewness"]],
    ranef_excess_kurtosis = rr[["excess_kurtosis"]],
    max_abs_std_resid = max(abs(dat$resid)) / sqrt(var_res),
    n_abs_std_resid_gt_3 = sum(abs(dat$resid) / sqrt(var_res) > 3)
  )
  fit_rows[[metric_name]] <- fit_row
  cat("\nFit and residual summary:\n")
  print(fit_row, row.names = FALSE, digits = 4)
  
  # Equal variance across groups: residual SD by method and by classifier.
  grp <- bind_rows(
    dat %>% group_by(level = as.character(method)) %>%
      summarise(resid_sd = sd(resid), .groups = "drop") %>% mutate(group = "method"),
    dat %>% group_by(level = as.character(classifier)) %>%
      summarise(resid_sd = sd(resid), .groups = "drop") %>% mutate(group = "classifier")
  ) %>%
    group_by(group) %>%
    mutate(ratio_to_smallest = resid_sd / min(resid_sd)) %>%
    ungroup() %>%
    mutate(metric = metric_name) %>%
    select(metric, group, level, resid_sd, ratio_to_smallest)
  group_rows[[metric_name]] <- grp
  cat("\nResidual SD by method and by classifier (ratio to the smallest group):\n")
  print(as.data.frame(grp %>% select(-metric)), row.names = FALSE, digits = 3)
  
  # Missing structure: mean residual in each method x IR x P cell.
  # If the model captured these combinations, the cell means would
  # all be close to 0 relative to the residual SD.
  cellres <- dat %>%
    group_by(method, ir_f, p_f) %>%
    summarise(mean_resid = mean(resid), .groups = "drop")
  cr <- data.frame(
    metric = metric_name,
    n_cells = nrow(cellres),
    sd_of_cell_mean_resid = sd(cellres$mean_resid),
    max_abs_cell_mean_resid = max(abs(cellres$mean_resid)),
    ratio_max_to_resid_sd = max(abs(cellres$mean_resid)) / sqrt(var_res)
  )
  cellres_rows[[metric_name]] <- cr
  cat("\nMean residual within method x IR x P cells (checks for a missing three-way interaction):\n")
  print(cr, row.names = FALSE, digits = 4)
  
  # Diagnostic plots: printed, then saved.
  p1 <- ggplot(dat, aes(fitted, resid)) +
    geom_point(alpha = 0.15, size = 0.5) +
    geom_hline(yintercept = 0, colour = "red") +
    geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 0.6, formula = y ~ x) +
    labs(title = "Residuals vs fitted", x = "Fitted", y = "Residual")
  p2 <- ggplot(dat, aes(sample = resid)) +
    stat_qq(alpha = 0.2, size = 0.5) + stat_qq_line(colour = "red") +
    labs(title = "Normal Q-Q: residuals", x = "Theoretical", y = "Sample")
  p3 <- ggplot(data.frame(re = re), aes(sample = re)) +
    stat_qq(size = 0.8) + stat_qq_line(colour = "red") +
    labs(title = "Normal Q-Q: scenario random effects", x = "Theoretical", y = "Sample")
  p4 <- ggplot(dat, aes(classifier, resid, fill = method)) +
    geom_boxplot(outlier.size = 0.3, linewidth = 0.25) +
    scale_fill_manual(values = method_cols) +
    labs(title = "Residuals by classifier and method", x = NULL, y = "Residual", fill = NULL) +
    theme(axis.text.x = element_text(angle = 40, hjust = 1))
  p_diag <- (p1 | p2 | p3) / p4 +
    plot_annotation(title = paste("Raw-scale LMM diagnostics:", metric_name))
  print(p_diag)
  save_fig(p_diag, paste0("step2_lmm_raw_diagnostics_", metric_name, ".pdf"), w = 13, h = 9)
}

fit_summary <- bind_rows(fit_rows)
cat("\n================ STEP 2: summary across metrics ================\n")
print(fit_summary %>% select(-warnings), row.names = FALSE, digits = 4)
cat("\nWarnings by metric:\n")
print(fit_summary %>% select(metric, singular, warnings), row.names = FALSE)
write_csv(fit_summary, file.path(OUT_TAB, "step2_lmm_raw_fit_summary.csv"))

group_summary <- bind_rows(group_rows)
write_csv(group_summary, file.path(OUT_TAB, "step2_lmm_raw_resid_sd_by_group.csv"))

cellres_summary <- bind_rows(cellres_rows)
cat("\nMethod x IR x P residual check, all metrics:\n")
print(cellres_summary, row.names = FALSE, digits = 4)
write_csv(cellres_summary, file.path(OUT_TAB, "step2_lmm_raw_cell_residuals.csv"))


# ------------------------------------------------------------
# 4. Step 2a: null model, ICC, and test of the scenario random
#    intercept. Run after Step 2.
#    ML fits are used for the likelihood-ratio tests.
# ------------------------------------------------------------
fixed_rhs <- value ~ method * ir_f + method * n_f + method * p_f + method * classifier

icc_rows <- list()
for (metric_name in METRICS) {
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(value = cell_mean, method, ir_f, n_f, p_f, classifier, scenario_id)
  
  # (a) Null model: random intercept only.
  null_fit <- lmer(value ~ 1 + (1 | scenario_id), data = dat, REML = FALSE)
  vc0 <- as.data.frame(VarCorr(null_fit))
  icc_null <- vc0$vcov[1] / sum(vc0$vcov)
  
  # (b) Is the random intercept needed in the null model?
  null_lm <- lm(value ~ 1, data = dat)
  lrt_null <- as.numeric(2 * (logLik(null_fit) - logLik(null_lm)))
  
  # (c) Is it still needed once the design factors are in the model?
  full_fit <- suppressMessages(lmer(
    update(fixed_rhs, . ~ . + (1 | scenario_id)), data = dat, REML = FALSE,
    control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  ))
  full_lm <- lm(fixed_rhs, data = dat)
  lrt_full <- as.numeric(2 * (logLik(full_fit) - logLik(full_lm)))
  vc1 <- as.data.frame(VarCorr(full_fit))
  icc_cond <- vc1$vcov[1] / sum(vc1$vcov)
  
  # p-values for a variance on the boundary: 0.5*chi2(0) + 0.5*chi2(1).
  icc_rows[[metric_name]] <- data.frame(
    metric = metric_name,
    icc_null_model = icc_null,
    lrt_random_intercept_null = lrt_null,
    p_null = if (lrt_null <= 1e-8) 1 else 0.5 * pchisq(lrt_null, 1, lower.tail = FALSE),
    icc_full_model = icc_cond,
    lrt_random_intercept_full = lrt_full,
    p_full = if (lrt_full <= 1e-8) 1 else 0.5 * pchisq(lrt_full, 1, lower.tail = FALSE),
    AIC_lm_full = AIC(full_lm),
    AIC_lmm_full = AIC(full_fit)
  )
}
icc_tab <- bind_rows(icc_rows)
cat("\n================ STEP 2a: null-model ICC and random-intercept tests ================\n")
print(icc_tab, row.names = FALSE, digits = 4)
write_csv(icc_tab, file.path(OUT_TAB, "step2a_icc_random_intercept.csv"))


# ------------------------------------------------------------
# 4. Step 3: mean structure.
#    M0 = current model
#    M1 = M0 + classifier x IR + classifier x N + classifier x P
#    M2 = M1 + method x IR x P
#    Compared by likelihood-ratio tests and AIC (ML fits).
#    Specificity uses a fixed-effects model (no random intercept),
#    as decided in Step 2a.
#    Then residual checks for the model with the lowest AIC.
# ------------------------------------------------------------
rhs_M0 <- "method * ir_f + method * n_f + method * p_f + method * classifier"
rhs_M1 <- paste(rhs_M0, "+ classifier:ir_f + classifier:n_f + classifier:p_f")
rhs_M2 <- paste(rhs_M1, "+ method:ir_f:p_f")
no_random <- c("Specificity")

fit_ml <- function(rhs, dat, metric_name) {
  if (metric_name %in% no_random) {
    lm(as.formula(paste("value ~", rhs)), data = dat)
  } else {
    suppressMessages(lmer(
      as.formula(paste("value ~", rhs, "+ (1 | scenario_id)")),
      data = dat, REML = FALSE,
      control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
    ))
  }
}
n_par <- function(m) attr(logLik(m), "df")
lrt <- function(small, big) {
  stat <- as.numeric(2 * (logLik(big) - logLik(small)))
  df <- n_par(big) - n_par(small)
  c(chisq = stat, df = df, p = pchisq(stat, df, lower.tail = FALSE))
}
skew_k <- function(x) {
  x <- x[is.finite(x)]
  m <- mean(x); s <- sd(x)
  c(skewness = mean((x - m)^3) / s^3, excess_kurtosis = mean((x - m)^4) / s^4 - 3)
}

cmp_rows <- list()
diag_rows <- list()
best_fits <- list()

for (metric_name in METRICS) {
  cat("\n================ STEP 3:", metric_name, "| mean structure ================\n")
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(value = cell_mean, method, ir_f, n_f, p_f, classifier, scenario_id)
  
  m0 <- fit_ml(rhs_M0, dat, metric_name)
  m1 <- fit_ml(rhs_M1, dat, metric_name)
  m2 <- fit_ml(rhs_M2, dat, metric_name)
  t01 <- lrt(m0, m1)
  t12 <- lrt(m1, m2)
  
  cmp <- data.frame(
    metric = metric_name,
    model = c("M0", "M1", "M2"),
    added_terms = c("current", "+ classifier x IR, N, P", "+ method x IR x P"),
    n_params = c(n_par(m0), n_par(m1), n_par(m2)),
    AIC = c(AIC(m0), AIC(m1), AIC(m2)),
    BIC = c(BIC(m0), BIC(m1), BIC(m2)),
    LRT_chisq = c(NA, t01[["chisq"]], t12[["chisq"]]),
    LRT_df = c(NA, t01[["df"]], t12[["df"]]),
    LRT_p = c(NA, t01[["p"]], t12[["p"]])
  )
  cmp_rows[[metric_name]] <- cmp
  cat("\nModel comparison (each LRT is against the model above it):\n")
  print(cmp, row.names = FALSE, digits = 5)
  
  best_name <- cmp$model[which.min(cmp$AIC)]
  best <- list(M0 = m0, M1 = m1, M2 = m2)[[best_name]]
  best_fits[[metric_name]] <- best
  cat("\nLowest AIC:", best_name, "\n")
  
  # Residual checks for the lowest-AIC model, next to M0.
  r0 <- residuals(m0)
  rb <- residuals(best)
  s0 <- skew_k(r0); sb <- skew_k(rb)
  sd_by_clf <- function(r) tapply(r, dat$classifier, sd)
  sd_by_meth <- function(r) tapply(r, dat$method, sd)
  dg <- data.frame(
    metric = metric_name,
    model = c("M0", best_name),
    resid_sd = c(sd(r0), sd(rb)),
    resid_skewness = c(s0[["skewness"]], sb[["skewness"]]),
    resid_excess_kurtosis = c(s0[["excess_kurtosis"]], sb[["excess_kurtosis"]]),
    n_abs_std_resid_gt_3 = c(sum(abs(r0) / sd(r0) > 3), sum(abs(rb) / sd(rb) > 3)),
    max_ratio_sd_classifier = c(max(sd_by_clf(r0)) / min(sd_by_clf(r0)),
                                max(sd_by_clf(rb)) / min(sd_by_clf(rb))),
    widest_classifier = c(names(which.max(sd_by_clf(r0))), names(which.max(sd_by_clf(rb)))),
    max_ratio_sd_method = c(max(sd_by_meth(r0)) / min(sd_by_meth(r0)),
                            max(sd_by_meth(rb)) / min(sd_by_meth(rb)))
  )
  dg <- dg[!duplicated(dg$model), , drop = FALSE]
  diag_rows[[metric_name]] <- dg
  cat("\nResidual checks, M0 against the lowest-AIC model:\n")
  print(dg, row.names = FALSE, digits = 4)
  
  pd <- dat %>% mutate(fitted = fitted(best), resid = rb)
  p1 <- ggplot(pd, aes(fitted, resid)) +
    geom_point(alpha = 0.15, size = 0.5) +
    geom_hline(yintercept = 0, colour = "red") +
    geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 0.6, formula = y ~ x) +
    labs(title = "Residuals vs fitted", x = "Fitted", y = "Residual")
  p2 <- ggplot(pd, aes(sample = resid)) +
    stat_qq(alpha = 0.2, size = 0.5) + stat_qq_line(colour = "red") +
    labs(title = "Normal Q-Q: residuals", x = "Theoretical", y = "Sample")
  p3 <- ggplot(pd, aes(classifier, resid, fill = method)) +
    geom_boxplot(outlier.size = 0.3, linewidth = 0.25) +
    scale_fill_manual(values = method_cols) +
    labs(title = "Residuals by classifier and method", x = NULL, y = "Residual", fill = NULL) +
    theme(axis.text.x = element_text(angle = 40, hjust = 1))
  p_diag <- (p1 | p2) / p3 +
    plot_annotation(title = paste0("Step 3 diagnostics (", best_name, "): ", metric_name))
  print(p_diag)
  save_fig(p_diag, paste0("step3_diagnostics_", metric_name, ".pdf"), w = 12, h = 9)
}

cmp_all <- bind_rows(cmp_rows)
diag_all <- bind_rows(diag_rows)
cat("\n================ STEP 3: summary across metrics ================\n")
print(cmp_all, row.names = FALSE, digits = 5)
write_csv(cmp_all, file.path(OUT_TAB, "step3_model_comparison.csv"))
cat("\n")
print(diag_all, row.names = FALSE, digits = 4)
write_csv(diag_all, file.path(OUT_TAB, "step3_residual_checks.csv"))


# ------------------------------------------------------------
# 4. Step 4: scale and variance structure.
#    Mean structure from Step 3: M2 for all metrics except
#    Specificity (M1, no random intercept).
#    Four candidate models per metric, all fitted by ML in glmmTMB:
#      A  raw scale, one residual variance          (Step 3 model)
#      B  raw scale, variance by classifier x method
#      C  logit scale, variance by classifier x method
#      D  beta (logit link), precision by classifier x method
#    AIC is put on the scale of the original metric (Jacobian for
#    the logit model), so all four are comparable.
#    MCC is rescaled to (MCC + 1) / 2 for C and D.
# ------------------------------------------------------------
library(glmmTMB)

rhs_M1 <- "method * ir_f + method * n_f + method * p_f + method * classifier + classifier:ir_f + classifier:n_f + classifier:p_f"
rhs_M2 <- paste(rhs_M1, "+ method:ir_f:p_f")
mean_rhs <- c(AUC_ROC = rhs_M2, Recall = rhs_M2, F1 = rhs_M2,
              Specificity = rhs_M1, GMean = rhs_M2, MCC = rhs_M2)
no_random <- c("Specificity")

skew_k <- function(x) {
  x <- x[is.finite(x)]
  m <- mean(x); s <- sd(x)
  c(skewness = mean((x - m)^3) / s^3, excess_kurtosis = mean((x - m)^4) / s^4 - 3)
}

ctrl <- glmmTMBControl(optCtrl = list(iter.max = 2000, eval.max = 2000))

# Pearson residuals computed directly, because some glmmTMB versions
# return NA for models with a dispersion formula.
#   Gaussian: (obs - fitted) / sigma_i
#   Beta:     (obs - mu) / sqrt(mu (1 - mu) / (1 + phi_i))
pearson_resid <- function(m, obs, family) {
  mu <- fitted(m)
  dsp <- predict(m, type = "disp")
  if (family == "beta") (obs - mu) / sqrt(mu * (1 - mu) / (1 + dsp)) else (obs - mu) / dsp
}

cmp_rows <- list()
step4_fits <- list()

for (metric_name in METRICS) {
  cat("\n================ STEP 4:", metric_name, "| scale and variance ================\n")
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(y = cell_mean, method, ir_f, n_f, p_f, classifier, scenario_id)
  
  # Bounded version in (0, 1), and its logit.
  if (metric_name == "MCC") {
    dat$u <- (dat$y + 1) / 2
    log_du_dy <- log(1 / 2)
  } else {
    dat$u <- dat$y
    log_du_dy <- 0
  }
  if (any(dat$u <= 0 | dat$u >= 1)) stop(metric_name, ": values at 0 or 1; logit and beta need an adjustment.")
  dat$z <- qlogis(dat$u)
  n <- nrow(dat)
  
  re_part <- if (metric_name %in% no_random) "" else " + (1 | scenario_id)"
  f_y <- as.formula(paste("y ~", mean_rhs[[metric_name]], re_part))
  f_z <- as.formula(paste("z ~", mean_rhs[[metric_name]], re_part))
  f_u <- as.formula(paste("u ~", mean_rhs[[metric_name]], re_part))
  
  fits <- list()
  t0 <- Sys.time()
  fits$A <- glmmTMB(f_y, data = dat, family = gaussian(), REML = FALSE, control = ctrl)
  fits$B <- glmmTMB(f_y, dispformula = ~ classifier * method, data = dat,
                    family = gaussian(), REML = FALSE, control = ctrl)
  fits$C <- glmmTMB(f_z, dispformula = ~ classifier * method, data = dat,
                    family = gaussian(), REML = FALSE, control = ctrl)
  fits$D <- glmmTMB(f_u, dispformula = ~ classifier * method, data = dat,
                    family = beta_family(link = "logit"), REML = FALSE, control = ctrl)
  cat(sprintf("Four models fitted in %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  step4_fits[[metric_name]] <- fits
  
  # Log-likelihood on the scale of the original metric y.
  #   A, B: already on y.
  #   C:    z = logit(u), u = a + b*y  ->  log|dz/dy| = -log(u(1-u)) + log|du/dy|
  #   D:    density of u  ->  log|du/dy|
  ll_y <- c(
    A = as.numeric(logLik(fits$A)),
    B = as.numeric(logLik(fits$B)),
    C = as.numeric(logLik(fits$C)) + sum(-log(dat$u * (1 - dat$u)) + log_du_dy),
    D = as.numeric(logLik(fits$D)) + n * log_du_dy
  )
  k <- sapply(fits, function(m) attr(logLik(m), "df"))
  # Converged = optimizer finished (code 0) AND positive-definite Hessian.
  conv <- sapply(fits, function(m) isTRUE(m$fit$convergence == 0) && isTRUE(m$sdr$pdHess))
  
  obs_of <- list(A = dat$y, B = dat$y, C = dat$z, D = dat$u)
  fam_of <- c(A = "gaussian", B = "gaussian", C = "gaussian", D = "beta")
  pres <- lapply(names(fits), function(nm) pearson_resid(fits[[nm]], obs_of[[nm]], fam_of[[nm]]))
  names(pres) <- names(fits)
  
  rows <- lapply(names(fits), function(nm) {
    m <- fits[[nm]]
    pr <- pres[[nm]]
    sk <- skew_k(pr)
    sd_clf <- tapply(pr, dat$classifier, sd)
    sd_met <- tapply(pr, dat$method, sd)
    fit_resp <- if (nm == "C") plogis(fitted(m)) else fitted(m)
    if (nm %in% c("C", "D") && metric_name == "MCC") fit_resp <- 2 * fit_resp - 1
    lo <- if (metric_name == "MCC") -1 else 0
    data.frame(
      metric = metric_name,
      model = nm,
      description = c(A = "raw, one variance", B = "raw, variance by classifier x method",
                      C = "logit, variance by classifier x method",
                      D = "beta, precision by classifier x method")[[nm]],
      converged = conv[[nm]],
      optimizer_code = m$fit$convergence,
      optimizer_message = m$fit$message,
      pd_hessian = isTRUE(m$sdr$pdHess),
      n_params = k[[nm]],
      logLik_y_scale = ll_y[[nm]],
      AIC_y_scale = -2 * ll_y[[nm]] + 2 * k[[nm]],
      pearson_skewness = sk[["skewness"]],
      pearson_excess_kurtosis = sk[["excess_kurtosis"]],
      n_abs_pearson_gt_3 = sum(abs(pr) > 3),
      max_ratio_sd_classifier = max(sd_clf) / min(sd_clf),
      max_ratio_sd_method = max(sd_met) / min(sd_met),
      n_fitted_outside_bounds = sum(fit_resp < lo | fit_resp > 1)
    )
  })
  cmp <- bind_rows(rows) %>%
    mutate(delta_AIC = ifelse(converged & !is.na(AIC_y_scale),
                              AIC_y_scale - min(AIC_y_scale[converged], na.rm = TRUE), NA))
  cmp_rows[[metric_name]] <- cmp
  cat("\nConvergence (converged = optimizer code 0 AND positive-definite Hessian):\n")
  print(cmp %>% select(model, optimizer_code, optimizer_message, pd_hessian, converged),
        row.names = FALSE)
  cat("\nModel comparison (AIC on the original scale; delta_AIC = 0 is best among converged models):\n")
  print(cmp %>% select(model, description, converged, n_params, AIC_y_scale, delta_AIC),
        row.names = FALSE, digits = 6)
  cat("\nResidual checks (Pearson residuals; a normal model gives about 28 beyond 3):\n")
  print(cmp %>% select(model, pearson_skewness, pearson_excess_kurtosis, n_abs_pearson_gt_3,
                       max_ratio_sd_classifier, max_ratio_sd_method, n_fitted_outside_bounds),
        row.names = FALSE, digits = 4)
  best_nm <- cmp$model[which.min(ifelse(cmp$converged, cmp$AIC_y_scale, NA))]
  cat("\nLowest AIC:", best_nm, "\n")
  
  # Diagnostic figure: Pearson residuals vs fitted and Q-Q for B, C, D.
  plot_df <- bind_rows(lapply(c("B", "C", "D"), function(nm) {
    data.frame(model = nm, fitted = fitted(fits[[nm]]), resid = pres[[nm]])
  })) %>%
    mutate(model = factor(model, levels = c("B", "C", "D"),
                          labels = c("B: raw, variance by group", "C: logit, variance by group",
                                     "D: beta, precision by group")))
  p1 <- ggplot(plot_df, aes(fitted, resid)) +
    geom_point(alpha = 0.12, size = 0.4) +
    geom_hline(yintercept = 0, colour = "red") +
    geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 0.6, formula = y ~ x) +
    facet_wrap(~ model, scales = "free", nrow = 1) +
    labs(x = "Fitted (model scale)", y = "Pearson residual")
  p2 <- ggplot(plot_df, aes(sample = resid)) +
    stat_qq(alpha = 0.15, size = 0.4) + stat_qq_line(colour = "red") +
    facet_wrap(~ model, scales = "free", nrow = 1) +
    labs(x = "Theoretical", y = "Sample")
  p_diag <- p1 / p2 + plot_annotation(title = paste("Step 4 diagnostics:", metric_name))
  print(p_diag)
  save_fig(p_diag, paste0("step4_diagnostics_", metric_name, ".pdf"), w = 13, h = 8)
}

cmp_all <- bind_rows(cmp_rows)
cat("\n================ STEP 4: summary across metrics ================\n")
print(cmp_all %>% select(metric, model, converged, AIC_y_scale, delta_AIC,
                         pearson_excess_kurtosis, n_abs_pearson_gt_3,
                         max_ratio_sd_classifier, n_fitted_outside_bounds),
      row.names = FALSE, digits = 5)
write_csv(cmp_all, file.path(OUT_TAB, "step4_scale_variance_comparison.csv"))


# ------------------------------------------------------------
# 4. Step 4b: refit the two credible candidates until they converge,
#    then compare them.
#      C  logit scale, residual variance by classifier x method
#      D  beta (logit link), precision by classifier x method
#    Stage 1: nlminb with 10,000 iterations/evaluations, started
#             from the Step 4 estimates when they are in memory.
#    Stage 2: only if Stage 1 fails, optim (BFGS) started from the
#             Stage 1 estimates.
#    Converged = optimizer code 0 AND positive-definite Hessian.
#    AIC is on the scale of the original metric (Jacobian for C).
#    The fits are kept in final_fits and saved to disk for Step 5.
# ------------------------------------------------------------
library(glmmTMB)

rhs_M1 <- "method * ir_f + method * n_f + method * p_f + method * classifier + classifier:ir_f + classifier:n_f + classifier:p_f"
rhs_M2 <- paste(rhs_M1, "+ method:ir_f:p_f")
mean_rhs <- c(AUC_ROC = rhs_M2, Recall = rhs_M2, F1 = rhs_M2,
              Specificity = rhs_M1, GMean = rhs_M2, MCC = rhs_M2)
no_random <- c("Specificity")

ctrl_long <- glmmTMBControl(optCtrl = list(iter.max = 1e4, eval.max = 1e4))
ctrl_bfgs <- glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"),
                            optCtrl = list(maxit = 1e4))

is_conv <- function(f) isTRUE(f$fit$convergence == 0) && isTRUE(f$sdr$pdHess)
conv_info <- function(f, stage) {
  g <- tryCatch(max(abs(f$obj$gr(f$fit$par))), error = function(e) NA_real_)
  msg <- if (is.null(f$fit$message)) "" else f$fit$message
  data.frame(
    stage = stage,
    optimizer_code = f$fit$convergence,
    optimizer_message = msg,
    pd_hessian = isTRUE(f$sdr$pdHess),
    max_abs_gradient = g,
    logLik_model_scale = as.numeric(logLik(f)),
    converged = is_conv(f)
  )
}
start_from <- function(f) {
  p <- f$fit$par
  split(unname(p), factor(names(p), levels = unique(names(p))))
}

final_fits <- list()
conv_rows <- list()
aic_rows <- list()

for (metric_name in METRICS) {
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(y = cell_mean, method, ir_f, n_f, p_f, classifier, scenario_id)
  if (metric_name == "MCC") {
    dat$u <- (dat$y + 1) / 2
    log_du_dy <- log(1 / 2)
  } else {
    dat$u <- dat$y
    log_du_dy <- 0
  }
  dat$z <- qlogis(dat$u)
  n <- nrow(dat)
  re_part <- if (metric_name %in% no_random) "" else " + (1 | scenario_id)"
  
  for (cand in c("C", "D")) {
    cat("\n================ STEP 4b:", metric_name, "| model", cand, "================\n")
    resp <- if (cand == "C") "z" else "u"
    fam <- if (cand == "C") gaussian() else beta_family(link = "logit")
    frm <- as.formula(paste(resp, "~", mean_rhs[[metric_name]], re_part))
    
    start1 <- NULL
    if (exists("step4_fits") && !is.null(step4_fits[[metric_name]][[cand]])) {
      start1 <- start_from(step4_fits[[metric_name]][[cand]])
      cat("Starting from the Step 4 estimates.\n")
    }
    
    t0 <- Sys.time()
    f1 <- glmmTMB(frm, dispformula = ~ classifier * method, data = dat,
                  family = fam, REML = FALSE, start = start1, control = ctrl_long)
    info <- conv_info(f1, "1: nlminb, 10000 evaluations")
    best <- f1
    if (!info$converged) {
      cat("Stage 1 did not converge (", info$optimizer_message, "). Running Stage 2 (BFGS).\n", sep = "")
      f2 <- glmmTMB(frm, dispformula = ~ classifier * method, data = dat,
                    family = fam, REML = FALSE, start = start_from(f1), control = ctrl_bfgs)
      info2 <- conv_info(f2, "2: optim BFGS from stage 1")
      info <- rbind(info, info2)
      if (info2$converged || is.na(info$logLik_model_scale[1]) ||
          isTRUE(info2$logLik_model_scale >= info$logLik_model_scale[1])) best <- f2
    }
    cat(sprintf("Time: %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    info$metric <- metric_name
    info$model <- cand
    conv_rows[[paste(metric_name, cand)]] <- info
    print(info %>% select(stage, optimizer_code, optimizer_message, pd_hessian,
                          max_abs_gradient, logLik_model_scale, converged),
          row.names = FALSE, digits = 6)
    cat("Final model", cand, "for", metric_name,
        if (is_conv(best)) "CONVERGED." else "did NOT converge.", "\n")
    final_fits[[metric_name]][[cand]] <- best
    
    # Log-likelihood on the scale of the original metric.
    ll <- as.numeric(logLik(best))
    ll_y <- if (cand == "C") ll + sum(-log(dat$u * (1 - dat$u)) + log_du_dy) else ll + n * log_du_dy
    k <- attr(logLik(best), "df")
    aic_rows[[paste(metric_name, cand)]] <- data.frame(
      metric = metric_name, model = cand, converged = is_conv(best),
      n_params = k, AIC_y_scale = -2 * ll_y + 2 * k
    )
  }
  
  a <- bind_rows(aic_rows[paste(metric_name, c("C", "D"))])
  a$delta_AIC <- ifelse(a$converged, a$AIC_y_scale - min(a$AIC_y_scale[a$converged]), NA)
  cat("\n---", metric_name, ": C against D (AIC on the original scale) ---\n")
  print(a, row.names = FALSE, digits = 6)
}

conv_all <- bind_rows(conv_rows) %>% select(metric, model, everything())
aic_all <- bind_rows(aic_rows) %>%
  group_by(metric) %>%
  mutate(delta_AIC = ifelse(converged, AIC_y_scale - min(AIC_y_scale[converged]), NA)) %>%
  ungroup()
cat("\n================ STEP 4b: convergence summary ================\n")
print(conv_all, row.names = FALSE, digits = 6)
write_csv(conv_all, file.path(OUT_TAB, "step4b_convergence.csv"))
cat("\n================ STEP 4b: C against D, all metrics ================\n")
print(as.data.frame(aic_all), row.names = FALSE, digits = 6)
write_csv(aic_all, file.path(OUT_TAB, "step4b_aic_C_vs_D.csv"))
saveRDS(final_fits, file.path(OUT_TAB, "step4b_final_fits.rds"))
cat("\nFitted models saved to", file.path(OUT_TAB, "step4b_final_fits.rds"), "\n")


# ------------------------------------------------------------
# 4. Step 4c: residual checks for the converged C and D models
#    from Step 4b (no refitting; uses final_fits in memory).
# ------------------------------------------------------------
if (!exists("final_fits")) final_fits <- readRDS(file.path(OUT_TAB, "step4b_final_fits.rds"))

skew_k <- function(x) {
  x <- x[is.finite(x)]
  m <- mean(x); s <- sd(x)
  c(skewness = mean((x - m)^3) / s^3, excess_kurtosis = mean((x - m)^4) / s^4 - 3)
}
pearson_resid <- function(m, obs, family) {
  mu <- fitted(m)
  dsp <- predict(m, type = "disp")
  if (family == "beta") (obs - mu) / sqrt(mu * (1 - mu) / (1 + dsp)) else (obs - mu) / dsp
}

chk_rows <- list()
plot_rows <- list()
for (metric_name in names(final_fits)) {
  dat <- long %>%
    filter(metric == metric_name) %>%
    transmute(y = cell_mean, method, classifier)
  dat$u <- if (metric_name == "MCC") (dat$y + 1) / 2 else dat$y
  dat$z <- qlogis(dat$u)
  for (cand in c("C", "D")) {
    m <- final_fits[[metric_name]][[cand]]
    obs <- if (cand == "C") dat$z else dat$u
    pr <- pearson_resid(m, obs, if (cand == "C") "gaussian" else "beta")
    sk <- skew_k(pr)
    sd_clf <- tapply(pr, dat$classifier, sd)
    sd_met <- tapply(pr, dat$method, sd)
    chk_rows[[paste(metric_name, cand)]] <- data.frame(
      metric = metric_name, model = cand,
      pearson_skewness = sk[["skewness"]],
      pearson_excess_kurtosis = sk[["excess_kurtosis"]],
      n_abs_pearson_gt_3 = sum(abs(pr) > 3),
      max_ratio_sd_classifier = max(sd_clf) / min(sd_clf),
      widest_classifier = names(which.max(sd_clf)),
      max_ratio_sd_method = max(sd_met) / min(sd_met)
    )
    plot_rows[[paste(metric_name, cand)]] <- data.frame(
      metric = metric_name, model = cand, fitted = fitted(m), resid = pr
    )
  }
}
chk_all <- bind_rows(chk_rows)
cat("\n================ STEP 4c: residual checks, converged C and D ================\n")
cat("(A well-fitting model gives about 28 residuals beyond 3 and ratios close to 1.)\n")
print(chk_all, row.names = FALSE, digits = 4)
write_csv(chk_all, file.path(OUT_TAB, "step4c_residual_checks_C_vs_D.csv"))

# Figures for the two metrics where C had the lower AIC.
for (metric_name in intersect(c("AUC_ROC", "MCC"), names(final_fits))) {
  pd <- bind_rows(plot_rows[paste(metric_name, c("C", "D"))]) %>%
    mutate(model = factor(model, levels = c("C", "D"),
                          labels = c("C: logit, variance by group", "D: beta, precision by group")))
  p1 <- ggplot(pd, aes(fitted, resid)) +
    geom_point(alpha = 0.12, size = 0.4) +
    geom_hline(yintercept = 0, colour = "red") +
    geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 0.6, formula = y ~ x) +
    facet_wrap(~ model, scales = "free", nrow = 1) +
    labs(x = "Fitted (model scale)", y = "Pearson residual")
  p2 <- ggplot(pd, aes(sample = resid)) +
    stat_qq(alpha = 0.15, size = 0.4) + stat_qq_line(colour = "red") +
    facet_wrap(~ model, scales = "free", nrow = 1) +
    labs(x = "Theoretical", y = "Sample")
  p <- p1 / p2 + plot_annotation(title = paste("Step 4c, converged C and D:", metric_name))
  print(p)
  save_fig(p, paste0("step4c_C_vs_D_", metric_name, ".pdf"), w = 10, h = 7)
}


# ------------------------------------------------------------
# 4. Step 5a: Type III Wald tests for the final model of each metric.
#    Final models (Step 4b/4c):
#      C (logit scale, variance by classifier x method): AUC_ROC, MCC
#      D (beta, precision by classifier x method): Recall, F1,
#        Specificity, GMean
#    Sum-to-zero contrasts are set at the top of the script, so
#    Type III tests average over the levels of the other factors.
#    Families:
#      method main effect: one test per metric (confirmatory)
#      method interactions: BH within each metric (exploratory)
#    Decisions printed here say which follow-up contrasts Step 5b runs.
# ------------------------------------------------------------
if (!exists("final_fits")) final_fits <- readRDS(file.path(OUT_TAB, "step4b_final_fits.rds"))
final_choice <- c(AUC_ROC = "C", Recall = "D", F1 = "D", Specificity = "D", GMean = "D", MCC = "C")
final_models <- lapply(names(final_choice), function(m) final_fits[[m]][[final_choice[[m]]]])
names(final_models) <- names(final_choice)
saveRDS(final_models, file.path(OUT_TAB, "step5_final_models.rds"))

method_terms <- c("method", "method:ir_f", "method:n_f", "method:p_f",
                  "method:classifier", "method:ir_f:p_f")
by_of <- c("method:ir_f" = "IR", "method:n_f" = "N", "method:p_f" = "P",
           "method:classifier" = "classifier", "method:ir_f:p_f" = "IR x P")

t3_rows <- list()
for (metric_name in names(final_models)) {
  cat("\n================ STEP 5a:", metric_name, "| model", final_choice[[metric_name]],
      "| Type III Wald tests ================\n")
  a <- car::Anova(final_models[[metric_name]], type = "III", component = "cond")
  tab <- data.frame(
    metric = metric_name,
    model = final_choice[[metric_name]],
    term = rownames(a),
    chisq = a$Chisq,
    df = a$Df,
    p = a$`Pr(>Chisq)`,
    stringsAsFactors = FALSE
  )
  tab <- tab[tab$term != "(Intercept)", ]
  tab$role <- ifelse(tab$term == "method", "confirmatory",
                     ifelse(tab$term %in% method_terms, "method interaction", "adjustment"))
  tab$p_bh_interactions <- NA_real_
  ii <- tab$role == "method interaction"
  tab$p_bh_interactions[ii] <- p.adjust(tab$p[ii], method = "BH")
  t3_rows[[metric_name]] <- tab
  
  print(tab %>% select(term, role, chisq, df, p, p_bh_interactions), row.names = FALSE, digits = 4)
  
  cat("\nDecisions:\n")
  pm <- tab$p[tab$term == "method"]
  cat(sprintf("  method main effect: p = %.3g -> %s\n", pm,
              if (pm < ALPHA) "significant. Pairwise method contrasts (Holm) WILL be run in Step 5b."
              else "not significant. Pairwise method contrasts will NOT be run."))
  for (it in intersect(names(by_of), tab$term)) {
    pb <- tab$p_bh_interactions[tab$term == it]
    cat(sprintf("  %-18s BH p = %.3g -> %s\n", it, pb,
                if (pb < ALPHA) paste0("significant. Method contrasts within each ", by_of[[it]],
                                       " level (BH) WILL be run in Step 5b.")
                else "not significant. No contrasts within its levels."))
  }
  if ("method:ir_f:p_f" %in% tab$term &&
      tab$p_bh_interactions[tab$term == "method:ir_f:p_f"] < ALPHA) {
    cat("  Note: the three-way term is significant, so method differences by IR and by P\n",
        "  are interpreted within IR x P cells rather than from the two-way terms alone.\n")
  }
}

t3_all <- bind_rows(t3_rows)
cat("\n================ STEP 5a: method terms, all metrics ================\n")
print(t3_all %>% filter(role != "adjustment") %>%
        select(metric, model, term, chisq, df, p, p_bh_interactions),
      row.names = FALSE, digits = 4)
write_csv(t3_all, file.path(OUT_TAB, "step5a_type3_tests.csv"))


# ------------------------------------------------------------
# 4. Step 5b: method contrasts from the final model of each metric.
#    Run only the families that Step 5a supported.
#      Overall pairwise method contrasts: Holm (3 pairs per metric).
#      Within IR, N, P, classifier, IR x P: BH within each family.
#    Effects are odds ratios on the logit scale (both final models
#    are on that scale; for model C the logit transform is declared
#    to emmeans). OR > 1 means the first method has the higher
#    expected value. Back-transformed means are on the 0-1 scale
#    (MCC is converted back from (MCC + 1) / 2).
#    Console: full detail for the primary metric, summaries for the
#    others. CSV files keep everything.
# ------------------------------------------------------------
library(emmeans)
if (!exists("final_models")) final_models <- readRDS(file.path(OUT_TAB, "step5_final_models.rds"))
if (!exists("t3_all")) t3_all <- read_csv(file.path(OUT_TAB, "step5a_type3_tests.csv"), show_col_types = FALSE)
final_choice <- c(AUC_ROC = "C", Recall = "D", F1 = "D", Specificity = "D", GMean = "D", MCC = "C")

families <- list(
  IR = list(term = "method:ir_f", by = "ir_f"),
  N = list(term = "method:n_f", by = "n_f"),
  P = list(term = "method:p_f", by = "p_f"),
  classifier = list(term = "method:classifier", by = "classifier"),
  IR_x_P = list(term = "method:ir_f:p_f", by = c("ir_f", "p_f"))
)

# emmeans on the logit scale; for model C, declare the logit transform.
emm_logit <- function(fit, metric_name, spec) {
  # data = fit$frame: the model's own data, so emmeans never looks up
  # a 'dat' object that a later loop may have overwritten.
  e <- emmeans(fit, spec, data = fit$frame)
  if (final_choice[[metric_name]] == "C") e <- update(e, tran = "logit")
  e
}
or_table <- function(ct) {
  s <- as.data.frame(summary(ct, type = "response", infer = c(TRUE, TRUE)))
  s$contrast <- gsub("[()]", "", as.character(s$contrast))
  names(s)[names(s) %in% c("odds.ratio", "ratio")] <- "odds_ratio"
  names(s)[names(s) %in% c("asymp.LCL", "lower.CL")] <- "OR_lower"
  names(s)[names(s) %in% c("asymp.UCL", "upper.CL")] <- "OR_upper"
  s
}
to_metric_scale <- function(x, metric_name) if (metric_name == "MCC") 2 * x - 1 else x

# Contrasts are only trustworthy from converged models.
not_conv <- names(final_models)[!vapply(final_models, function(f)
  isTRUE(f$fit$convergence == 0) && isTRUE(f$sdr$pdHess), logical(1))]
if (length(not_conv)) stop("These final models did not converge: ", paste(not_conv, collapse = ", "))

overall_rows <- list()
emm_rows <- list()
by_rows <- list()

for (metric_name in names(final_models)) {
  fit <- final_models[[metric_name]]
  tm <- t3_all %>% filter(metric == metric_name)
  is_primary <- metric_name == PRIMARY_METRIC
  cat("\n================ STEP 5b:", metric_name, "| model", final_choice[[metric_name]],
      if (is_primary) "(primary)" else "", "================\n")
  
  # ---- Overall method means and pairwise contrasts (Holm) ----
  if (tm$p[tm$term == "method"] < ALPHA) {
    e <- emm_logit(fit, metric_name, ~ method)
    em <- as.data.frame(summary(e, type = "response"))
    resp_col <- intersect(c("response", "prob", "rate", "emmean"), names(em))[1]
    lcl <- intersect(c("asymp.LCL", "lower.CL"), names(em))[1]
    ucl <- intersect(c("asymp.UCL", "upper.CL"), names(em))[1]
    em_out <- data.frame(
      metric = metric_name, method = em$method,
      mean = to_metric_scale(em[[resp_col]], metric_name),
      lower = to_metric_scale(em[[lcl]], metric_name),
      upper = to_metric_scale(em[[ucl]], metric_name)
    )
    emm_rows[[metric_name]] <- em_out
    cat("\nModel-based mean of each method (back-transformed, averaged over all other factors):\n")
    print(em_out %>% select(-metric), row.names = FALSE, digits = 4)
    
    ct <- contrast(e, method = "pairwise", adjust = "holm")
    ov <- or_table(ct)
    ov$metric <- metric_name
    ov$favours <- ifelse(ov$odds_ratio > 1, sub(" / .*", "", ov$contrast), sub(".* / ", "", ov$contrast))
    overall_rows[[metric_name]] <- ov
    cat("\nPairwise method contrasts (odds ratios; Holm-adjusted p):\n")
    print(ov %>% select(contrast, odds_ratio, OR_lower, OR_upper, p.value, favours),
          row.names = FALSE, digits = 4)
  } else {
    cat("\nMethod main effect not significant in Step 5a: no overall contrasts.\n")
  }
  
  # ---- Contrasts within the levels of each supported family (BH) ----
  for (fname in names(families)) {
    fam <- families[[fname]]
    row <- tm %>% filter(term == fam$term)
    if (!nrow(row)) next
    if (!(row$p_bh_interactions < ALPHA)) {
      cat("\n", fname, ": interaction not significant after BH; no contrasts.\n", sep = "")
      next
    }
    spec <- as.formula(paste("~ method |", paste(fam$by, collapse = " + ")))
    e <- emm_logit(fit, metric_name, spec)
    ct <- contrast(e, method = "pairwise", adjust = "none")
    tab <- or_table(ct)
    tab$p_bh <- p.adjust(tab$p.value, method = "BH")
    tab$level <- do.call(paste, c(lapply(fam$by, function(v) as.character(tab[[v]])), sep = " | "))
    tab$favours <- ifelse(tab$p_bh >= ALPHA, "no difference",
                          ifelse(tab$odds_ratio > 1, sub(" / .*", "", tab$contrast),
                                 sub(".* / ", "", tab$contrast)))
    tab$metric <- metric_name
    tab$family <- fname
    keep <- tab %>% select(metric, family, level, contrast, odds_ratio, OR_lower, OR_upper,
                           p_unadj = p.value, p_bh, favours)
    by_rows[[paste(metric_name, fname)]] <- keep
    
    summ <- keep %>%
      count(contrast, favours) %>%
      tidyr::pivot_wider(names_from = favours, values_from = n, values_fill = 0)
    cat("\n", fname, ": number of levels (of ", length(unique(keep$level)),
        ") favouring each method, BH-adjusted:\n", sep = "")
    print(as.data.frame(summ), row.names = FALSE)
    
    if (is_primary && fname != "IR_x_P") {
      cat("\n", fname, ": contrasts in every level (", PRIMARY_METRIC, "):\n", sep = "")
      print(keep %>% select(level, contrast, odds_ratio, OR_lower, OR_upper, p_bh, favours),
            row.names = FALSE, digits = 3)
    }
    if (is_primary && fname == "IR_x_P") {
      cat("\nIR x P: CostSensitive against SMOTE-NC in each cell (", PRIMARY_METRIC, "):\n", sep = "")
      print(keep %>% filter(grepl("CostSensitive", contrast) & grepl("SMOTE", contrast)) %>%
              select(level, contrast, odds_ratio, p_bh, favours),
            row.names = FALSE, digits = 3)
      cat("(All three pairs for every IR x P cell are in the CSV file.)\n")
    }
  }
}

overall_all <- bind_rows(overall_rows)
emm_all <- bind_rows(emm_rows)
by_all <- bind_rows(by_rows)

cat("\n================ STEP 5b: overall method contrasts, all metrics ================\n")
print(emm_all, row.names = FALSE, digits = 4)
cat("\n")
print(overall_all %>% select(metric, contrast, odds_ratio, OR_lower, OR_upper, p.value, favours),
      row.names = FALSE, digits = 4)
write_csv(emm_all, file.path(OUT_TAB, "step5b_method_means.csv"))
write_csv(overall_all, file.path(OUT_TAB, "step5b_overall_contrasts.csv"))
write_csv(by_all, file.path(OUT_TAB, "step5b_contrasts_by_level.csv"))

cat("\n================ STEP 5b: levels favouring each method, all metrics ================\n")
by_summary <- by_all %>%
  count(metric, family, contrast, favours) %>%
  tidyr::pivot_wider(names_from = favours, values_from = n, values_fill = 0)
print(as.data.frame(by_summary), row.names = FALSE)
write_csv(by_summary, file.path(OUT_TAB, "step5b_contrast_summary.csv"))


# ------------------------------------------------------------
# Figure 7: model-based Recall odds ratio, SMOTE-NC versus
# CostSensitive, in every IR x P cell (from Step 5b).
# Runs after Step 5b (uses by_all, or reads the saved CSV).
# ------------------------------------------------------------
if (!exists("by_all")) by_all <- read_csv(file.path(OUT_TAB, "step5b_contrasts_by_level.csv"), show_col_types = FALSE)

fig7_data <- by_all %>%
  filter(metric == PRIMARY_METRIC, family == "IR_x_P", contrast == "SMOTE-NC / CostSensitive") %>%
  tidyr::separate(level, into = c("ir", "p"), sep = " \\| ") %>%
  mutate(
    ir = factor(ir, levels = levels(raw$ir_f)),
    p = factor(p, levels = levels(raw$p_f)),
    log2_or = log2(odds_ratio),
    label = ifelse(p_bh < ALPHA, sprintf("%.2f", odds_ratio), sprintf("(%.2f)", odds_ratio))
  )
lim <- max(abs(fig7_data$log2_or))

fig7 <- ggplot(fig7_data, aes(x = ir, y = p, fill = log2_or)) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(aes(label = label), size = 3) +
  scale_fill_gradient2(
    low = method_cols[["CostSensitive"]], mid = "white", high = method_cols[["SMOTE-NC"]],
    midpoint = 0, limits = c(-lim, lim),
    breaks = log2(c(0.8, 1, 1.25, 1.6)), labels = c("0.8", "1", "1.25", "1.6"),
    name = "Odds ratio\nSMOTE-NC / CostSensitive"
  ) +
  labs(x = "Imbalance ratio", y = "Proportion of categorical predictors") +
  theme_manuscript +
  theme(legend.position = "right")
print(fig7)
save_fig_ms(fig7, "Figure7_recall_or_ir_by_p", w = 9, h = 4.5)


# ------------------------------------------------------------
# 4. Step 5c: (a) model-based means on the original scale for each
#    method within each factor level (primary metric), and
#    (b) diagnostic figure for the six final models.
#    Uses the converged final models from Step 5a (no refitting).
# ------------------------------------------------------------
library(emmeans)
if (!exists("final_models")) final_models <- readRDS(file.path(OUT_TAB, "step5_final_models.rds"))
final_choice <- c(AUC_ROC = "C", Recall = "D", F1 = "D", Specificity = "D", GMean = "D", MCC = "C")

# ---- (a) Model-based means by factor level ----------------------
emm_resp <- function(fit, metric_name, by) {
  spec <- as.formula(paste("~ method |", paste(by, collapse = " + ")))
  e <- emmeans(fit, spec, data = fit$frame)
  if (final_choice[[metric_name]] == "C") e <- update(e, tran = "logit")
  s <- as.data.frame(summary(e, type = "response"))
  resp <- intersect(c("response", "prob", "emmean"), names(s))[1]
  s$mean <- s[[resp]]
  if (metric_name == "MCC") s$mean <- 2 * s$mean - 1
  s$level <- do.call(paste, c(lapply(by, function(v) as.character(s[[v]])), sep = " | "))
  s %>% select(level, method, mean)
}

families <- list(IR = "ir_f", N = "n_f", P = "p_f", classifier = "classifier",
                 IR_x_P = c("ir_f", "p_f"))
mean_rows <- list()
fit_p <- final_models[[PRIMARY_METRIC]]
for (fname in names(families)) {
  m <- emm_resp(fit_p, PRIMARY_METRIC, families[[fname]]) %>%
    tidyr::pivot_wider(names_from = method, values_from = mean) %>%
    mutate(family = fname, metric = PRIMARY_METRIC,
           diff_Cost_minus_SMOTE = CostSensitive - `SMOTE-NC`,
           diff_CTGAN_minus_SMOTE = CTGAN - `SMOTE-NC`)
  mean_rows[[fname]] <- m
  cat("\n================ STEP 5c: model-based", PRIMARY_METRIC, "by", fname, "================\n")
  print(as.data.frame(m %>% select(level, `SMOTE-NC`, CostSensitive, CTGAN,
                                   diff_Cost_minus_SMOTE, diff_CTGAN_minus_SMOTE)),
        row.names = FALSE, digits = 3)
}
means_by_level <- bind_rows(mean_rows)
write_csv(means_by_level, file.path(OUT_TAB, "step5c_model_means_by_level.csv"))

# ---- (b) Diagnostic figure for the final models -----------------
pearson_resid <- function(m, obs, family) {
  mu <- fitted(m)
  dsp <- predict(m, type = "disp")
  if (family == "beta") (obs - mu) / sqrt(mu * (1 - mu) / (1 + dsp)) else (obs - mu) / dsp
}
metric_labels <- c(AUC_ROC = "AUC-ROC", Recall = "Recall", F1 = "F1",
                   Specificity = "Specificity", GMean = "G-mean", MCC = "MCC")
diag_df <- bind_rows(lapply(names(final_models), function(metric_name) {
  f <- final_models[[metric_name]]
  obs <- model.response(model.frame(f))
  fam <- if (final_choice[[metric_name]] == "D") "beta" else "gaussian"
  data.frame(
    metric = factor(metric_labels[[metric_name]], levels = metric_labels),
    model = if (fam == "beta") "beta" else "logit-scale LMM",
    fitted = fitted(f),
    resid = pearson_resid(f, obs, fam)
  )
}))

cat("\n================ STEP 5c: final-model residual summary ================\n")
print(as.data.frame(diag_df %>% group_by(metric, model) %>%
                      summarise(n_abs_gt_3 = sum(abs(resid) > 3),
                                pct_abs_gt_3 = 100 * mean(abs(resid) > 3), .groups = "drop")),
      row.names = FALSE, digits = 3)

p_rf <- ggplot(diag_df, aes(fitted, resid)) +
  geom_point(alpha = 0.08, size = 0.3) +
  geom_hline(yintercept = 0, colour = "red", linewidth = 0.4) +
  geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 0.5, formula = y ~ x) +
  facet_wrap(~ metric, scales = "free_x", nrow = 1) +
  labs(x = "Fitted value (model scale)", y = "Pearson residual") +
  theme_manuscript
p_qq <- ggplot(diag_df, aes(sample = resid)) +
  stat_qq(alpha = 0.1, size = 0.3) +
  stat_qq_line(colour = "red", linewidth = 0.4) +
  facet_wrap(~ metric, nrow = 1) +
  labs(x = "Theoretical quantile", y = "Sample quantile") +
  theme_manuscript
fig_diag <- p_rf / p_qq
print(fig_diag)
save_fig_ms(fig_diag, "Figure8_final_model_diagnostics", w = 14, h = 6)

# ------------------------------------------------------------
# 5. Sensitivity analysis: Friedman test with Nemenyi post-hoc
#    (replaces the old section 5 of the script).
#    Block = scenario x classifier (3,456 blocks); the 3 methods are
#    ranked within each block (rank 1 = highest value = best).
#    (a) Overall, for every metric: Friedman with the Iman-Davenport
#        correction; omnibus p-values Holm-adjusted across the 6
#        metrics; Nemenyi post-hoc only where the adjusted p < ALPHA.
#    (b) Primary metric within each level of IR, N, P, and classifier:
#        omnibus p-values BH-adjusted within each factor; Nemenyi only
#        for levels that remain significant.
#    Everything is printed on the console before it is saved.
# ------------------------------------------------------------
friedman_nemenyi <- function(mat, gate_p = NULL) {
  mat <- mat[complete.cases(mat), , drop = FALSE]
  N <- nrow(mat); k <- ncol(mat)
  rk <- t(apply(mat, 1, function(x) rank(-x, ties.method = "average")))
  colnames(rk) <- colnames(mat)
  R <- colMeans(rk)
  ft <- friedman.test(mat)
  chi2 <- unname(ft$statistic)
  denom <- N * (k - 1) - chi2
  FF <- if (denom <= 1e-8) Inf else (N - 1) * chi2 / denom
  p_id <- if (is.infinite(FF)) 0 else pf(FF, k - 1, (k - 1) * (N - 1), lower.tail = FALSE)
  se <- sqrt(k * (k + 1) / (6 * N))
  CD <- qtukey(1 - ALPHA, k, Inf) / sqrt(2) * se
  omni <- data.frame(N_blocks = N, friedman_chi2 = chi2, p_friedman = unname(ft$p.value),
                     iman_F = FF, df1 = k - 1, df2 = (k - 1) * (N - 1), p_iman = p_id, CD = CD)
  for (m in colnames(mat)) omni[[paste0("rank_", m)]] <- unname(R[m])
  omni$best_rank <- names(R)[which.min(R)]
  post <- NULL
  if (!is.null(gate_p) && gate_p < ALPHA) {
    post <- bind_rows(lapply(combn(colnames(mat), 2, simplify = FALSE), function(pm) {
      d <- abs(R[[pm[1]]] - R[[pm[2]]])
      data.frame(method_1 = pm[1], method_2 = pm[2],
                 mean_rank_1 = R[[pm[1]]], mean_rank_2 = R[[pm[2]]],
                 abs_rank_diff = d, CD = CD,
                 p_nemenyi = ptukey(d / se * sqrt(2), k, Inf, lower.tail = FALSE),
                 significant = d >= CD,
                 better = if (R[[pm[1]]] < R[[pm[2]]]) pm[1] else pm[2])
    }))
  }
  list(omnibus = omni, posthoc = post, ranks = R, CD = CD, N = N)
}

block_matrix <- function(metric_name, keep = NULL) {
  d <- long %>% filter(metric == metric_name)
  if (!is.null(keep)) d <- d %>% filter(!!keep)
  w <- d %>%
    select(scenario_id, classifier, method, cell_mean) %>%
    tidyr::pivot_wider(names_from = method, values_from = cell_mean)
  as.matrix(w[, METHODS])
}

# ---- (a) Overall, all metrics --------------------------------
cat("\n================ SENSITIVITY (a): Friedman across all blocks, every metric ================\n")
sens_fits <- lapply(METRICS, function(m) friedman_nemenyi(block_matrix(m)))
names(sens_fits) <- METRICS
omni_all <- bind_rows(lapply(METRICS, function(m) cbind(metric = m, sens_fits[[m]]$omnibus)))
omni_all$p_iman_holm <- p.adjust(omni_all$p_iman, method = "holm")
print(omni_all %>% select(metric, N_blocks, friedman_chi2, iman_F, df1, df2, p_iman, p_iman_holm,
                          starts_with("rank_"), CD), row.names = FALSE, digits = 4)
write_csv(omni_all, file.path(OUT_TAB, "sensitivity_friedman_overall.csv"))

post_all <- list()
for (m in METRICS) {
  p_adj <- omni_all$p_iman_holm[omni_all$metric == m]
  cat(sprintf("\n%s: Holm-adjusted Iman-Davenport p = %.3g -> %s\n", m, p_adj,
              if (p_adj < ALPHA) "significant. Nemenyi post-hoc IS performed."
              else "not significant. Nemenyi post-hoc is NOT performed."))
  if (p_adj < ALPHA) {
    ph <- friedman_nemenyi(block_matrix(m), gate_p = p_adj)$posthoc
    ph$metric <- m
    post_all[[m]] <- ph
    print(ph %>% select(method_1, method_2, mean_rank_1, mean_rank_2, abs_rank_diff, CD,
                        p_nemenyi, significant, better), row.names = FALSE, digits = 4)
  }
}
post_all <- bind_rows(post_all)
write_csv(post_all, file.path(OUT_TAB, "sensitivity_nemenyi_overall.csv"))

# ---- (b) Primary metric within each factor level ---------------
strata <- list(IR = "ir_f", N = "n_f", P = "p_f", classifier = "classifier")
lvl_omni <- list()
lvl_post <- list()
for (fname in names(strata)) {
  v <- strata[[fname]]
  lvls <- levels(raw[[v]])
  first <- lapply(lvls, function(lv) {
    mat <- block_matrix(PRIMARY_METRIC, rlang::expr(as.character(.data[[!!v]]) == !!lv))
    list(mat = mat, res = friedman_nemenyi(mat))
  })
  p_raw <- vapply(first, function(x) x$res$omnibus$p_iman, numeric(1))
  p_bh <- p.adjust(p_raw, method = "BH")
  for (i in seq_along(lvls)) {
    res <- friedman_nemenyi(first[[i]]$mat, gate_p = p_bh[i])
    o <- cbind(metric = PRIMARY_METRIC, factor = fname, level = lvls[i], res$omnibus, p_iman_bh = p_bh[i])
    lvl_omni[[paste(fname, lvls[i])]] <- o
    if (!is.null(res$posthoc)) {
      lvl_post[[paste(fname, lvls[i])]] <- cbind(metric = PRIMARY_METRIC, factor = fname,
                                                 level = lvls[i], res$posthoc)
    }
  }
  cat("\n================ SENSITIVITY (b):", PRIMARY_METRIC, "within each", fname, "level ================\n")
  tab <- bind_rows(lvl_omni[paste(fname, lvls)])
  print(tab %>% transmute(level, N_blocks, `rank_SMOTE-NC`, rank_CostSensitive, rank_CTGAN,
                          p_iman, p_iman_bh,
                          nemenyi = ifelse(p_iman_bh < ALPHA, "performed", "not performed")),
        row.names = FALSE, digits = 3)
  ph <- bind_rows(lvl_post[intersect(paste(fname, lvls), names(lvl_post))])
  if (nrow(ph)) {
    cat("Nemenyi, SMOTE-NC against CostSensitive, in the significant levels:\n")
    print(ph %>% filter((method_1 == "SMOTE-NC" & method_2 == "CostSensitive") |
                          (method_1 == "CostSensitive" & method_2 == "SMOTE-NC")) %>%
            select(level, abs_rank_diff, CD, p_nemenyi, significant, better),
          row.names = FALSE, digits = 3)
  }
}
lvl_omni <- bind_rows(lvl_omni)
lvl_post <- bind_rows(lvl_post)
write_csv(lvl_omni, file.path(OUT_TAB, "sensitivity_friedman_by_level.csv"))
write_csv(lvl_post, file.path(OUT_TAB, "sensitivity_nemenyi_by_level.csv"))

# ---- Mean ranks of the primary metric by level (figure) --------
rank_df <- lvl_omni %>%
  filter(factor != "classifier") %>%
  select(factor, level, starts_with("rank_")) %>%
  tidyr::pivot_longer(starts_with("rank_"), names_to = "method", values_to = "mean_rank") %>%
  mutate(method = factor(sub("^rank_", "", method), levels = METHODS),
         factor = factor(factor, levels = c("IR", "N", "P"),
                         labels = c("Imbalance ratio", "Sample size", "Categorical predictors")),
         level = factor(level, levels = unique(c(levels(raw$ir_f), levels(raw$n_f), levels(raw$p_f)))))
fig_rank <- ggplot(rank_df, aes(level, mean_rank, colour = method, group = method)) +
  geom_hline(yintercept = 2, linetype = 2, colour = "grey60") +
  geom_line(linewidth = 0.7) +
  geom_point(size = 1.8) +
  facet_wrap(~ factor, scales = "free_x", nrow = 1) +
  scale_colour_manual(values = method_cols) +
  scale_y_reverse(limits = c(3, 1)) +
  labs(x = NULL, y = "Mean Friedman rank (1 = best)", colour = NULL) +
  theme_manuscript +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
print(fig_rank)
save_fig_ms(fig_rank, "Figure9_recall_friedman_ranks", w = 11, h = 4.2)























