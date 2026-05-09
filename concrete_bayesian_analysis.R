# Predicting Concrete Compressive Strength with Bayesian Regression
# Final Project – MATH 6318
# Author: Md Mottakin

library(rethinking)   
library(readxl)
library(dplyr)
library(ggplot2)
library(GGally)
library(bayesplot)
library(tidyr)
library(gridExtra)
library(viridis)

set.seed(2024)  

# SECTION 1 – DATA LOADING & CLEANING

# 1.1  Load raw Excel file
raw <- read_excel("Concrete_Data.xls")

# Rename columns to clean, short variable names
colnames(raw) <- c("cement", "slag", "flyash", "water",
                   "superplast", "coarse_agg", "fine_agg", "age", "strength")

cat("Dataset Dimensions\n")
cat("Observations:", nrow(raw), "\n")
cat("Variables:   ", ncol(raw), "\n\n")

# 1.2  Check for missing values
cat("=== Missing Values per Column ===\n")
print(colSums(is.na(raw)))
cat("\n")

#1.3  Quick summary of raw data
cat("=== Descriptive Statistics (Raw) ===\n")
print(summary(raw))


# SECTION 2 – EXPLORATORY DATA ANALYSIS (EDA)


# 2.1  Distribution of the response variable (compressive strength) 
p_hist <- ggplot(raw, aes(x = strength)) +
  geom_histogram(bins = 40, fill = "#2E86AB", color = "white", alpha = 0.85) +
  geom_vline(xintercept = mean(raw$strength), color = "#E84855",
             linetype = "dashed", linewidth = 1) +
  labs(title = "Distribution of Concrete Compressive Strength",
       subtitle = paste0("Mean = ", round(mean(raw$strength), 2),
                         " MPa  |  SD = ", round(sd(raw$strength), 2), " MPa"),
       x = "Compressive Strength (MPa)", y = "Count") +
  theme_minimal(base_size = 13)

print(p_hist)

#2.2  Distribution of all predictors
raw_long <- raw %>%
  pivot_longer(cols = -strength, names_to = "variable", values_to = "value")

var_labels <- c(cement     = "Cement (kg/m³)",
                slag       = "Blast Furnace Slag (kg/m³)",
                flyash     = "Fly Ash (kg/m³)",
                water      = "Water (kg/m³)",
                superplast = "Superplasticizer (kg/m³)",
                coarse_agg = "Coarse Aggregate (kg/m³)",
                fine_agg   = "Fine Aggregate (kg/m³)",
                age        = "Age (days)")

p_predictors <- ggplot(raw_long, aes(x = value, fill = variable)) +
  geom_histogram(bins = 30, color = "white", alpha = 0.85) +
  facet_wrap(~variable, scales = "free",
             labeller = labeller(variable = var_labels)) +
  scale_fill_viridis_d(guide = "none") +
  labs(title = "Distributions of Concrete Mix Design Variables",
       x = "Value", y = "Count") +
  theme_minimal(base_size = 11)

print(p_predictors)

# 2.3  Correlation matrix (pairs plot)
p_pairs <- ggpairs(raw,
                   columns = 1:9,
                   columnLabels = c("Cement","Slag","Fly Ash","Water",
                                    "Superpl.","Coarse","Fine","Age","Strength"),
                   lower  = list(continuous = wrap("points", alpha = 0.15,
                                                   size = 0.6, color = "#2E86AB")),
                   diag   = list(continuous = wrap("densityDiag", fill = "#2E86AB",
                                                   alpha = 0.5)),
                   upper  = list(continuous = wrap("cor", size = 3.5))) +
  labs(title = "Pairwise Relationships Among All Variables") +
  theme_minimal(base_size = 9)

print(p_pairs)

# 2.4  Scatter plots: top predictors vs. strength
key_preds <- c("cement", "water", "age", "superplast")

plots_scatter <- lapply(key_preds, function(v) {
  ggplot(raw, aes_string(x = v, y = "strength")) +
    geom_point(alpha = 0.3, color = "#2E86AB", size = 1.2) +
    geom_smooth(method = "loess", color = "#E84855", se = TRUE, linewidth = 1) +
    labs(x = var_labels[v], y = "Strength (MPa)",
         title = paste("Strength vs.", var_labels[v])) +
    theme_minimal(base_size = 11)
})

grid.arrange(grobs = plots_scatter, ncol = 2,
             top = "Key Predictor Relationships with Compressive Strength")

# 2.5  Water-to-Cement ratio (engineering feature)
raw <- raw %>% mutate(w_c_ratio = water / cement)

p_wc <- ggplot(raw, aes(x = w_c_ratio, y = strength)) +
  geom_point(alpha = 0.3, color = "#2E86AB", size = 1.2) +
  geom_smooth(method = "loess", color = "#E84855", se = TRUE, linewidth = 1) +
  labs(title = "Compressive Strength vs. Water-to-Cement Ratio",
       x = "Water/Cement Ratio", y = "Strength (MPa)") +
  theme_minimal(base_size = 13)

print(p_wc)

# 2.6  Age effect (log scale)
raw <- raw %>% mutate(log_age = log(age))

p_age <- ggplot(raw, aes(x = log_age, y = strength)) +
  geom_point(alpha = 0.3, color = "#2E86AB", size = 1.2) +
  geom_smooth(method = "lm", color = "#E84855", se = TRUE, linewidth = 1) +
  labs(title = "Strength vs. log(Age) – Linearizing the Age Effect",
       x = "log(Age in days)", y = "Strength (MPa)") +
  theme_minimal(base_size = 13)

print(p_age)


# SECTION 3 – DATA STANDARDIZATION
# Standardizing predictors is critical in Bayesian regression:
#   - Places all predictors on a common scale → enables meaningful priors
#   - Makes posterior sampling more efficient (better geometry for MCMC)
#   - Allows direct comparison of coefficient magnitudes

# Standardise function: (x - mean(x)) / sd(x)
std <- function(x) (x - mean(x)) / sd(x)

dat <- raw %>%
  mutate(
    S       = std(strength),         
    Cement  = std(cement),
    Slag    = std(slag),
    Flyash  = std(flyash),
    Water   = std(water),
    SP      = std(superplast),        
    CA      = std(coarse_agg),
    FA      = std(fine_agg),
    LogAge  = std(log_age),
    WC      = std(w_c_ratio)
  )

cat("\n=== Standardised Response (S) ===\n")
cat("Mean:", round(mean(dat$S), 6), " SD:", round(sd(dat$S), 6), "\n")

# Convert to list for rethinking
d <- as.list(dat)


# SECTION 4 – PRIOR PREDICTIVE SIMULATION

n_sim <- 100
prior_sim <- data.frame(
  x   = seq(-2.5, 2.5, length.out = 200)
)

set.seed(42)
alphas <- rnorm(n_sim, 0, 0.5)
betas  <- rnorm(n_sim, 0, 0.5)
sigmas <- rexp(n_sim, 1)

prior_lines <- do.call(rbind, lapply(seq_len(n_sim), function(i) {
  data.frame(
    x   = seq(-2.5, 2.5, length.out = 200),
    y   = alphas[i] + betas[i] * seq(-2.5, 2.5, length.out = 200),
    sim = i
  )
}))

p_prior <- ggplot(prior_lines, aes(x = x, y = y, group = sim)) +
  geom_line(alpha = 0.2, color = "#2E86AB") +
  geom_hline(yintercept = c(-3, 3), linetype = "dashed",
             color = "#E84855", linewidth = 0.8) +
  annotate("text", x = -2.4, y = 3.15, label = "+3 SD", color = "#E84855", size = 3.5) +
  annotate("text", x = -2.4, y = -3.15, label = "−3 SD", color = "#E84855", size = 3.5) +
  labs(title = "Prior Predictive Simulation",
       subtitle = "100 lines drawn from alpha ~ N(0,0.5), beta ~ N(0,0.5)",
       x = "Standardised Predictor", y = "Standardised Strength") +
  theme_minimal(base_size = 13)

print(p_prior)

# SECTION 5 – BAYESIAN MODEL SPECIFICATION AND FITTING
# MODEL 1: Baseline – Cement, Water, Log-Age
cat("\n=== Fitting Model 1 (Baseline: cement + water + log-age) ===\n")

m1 <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha + bCement * Cement + bWater * Water + bLogAge * LogAge,
    alpha  ~ dnorm(0, 0.5),
    bCement  ~ dnorm(0, 0.5),
    bWater   ~ dnorm(0, 0.5),
    bLogAge  ~ dnorm(0, 0.5),
    sigma    ~ dexp(1)
  ),
  data = d
)

cat("\n--- Model 1 Posterior Summary ---\n")
print(precis(m1))

# MODEL 2: Full Main Effects – All 8 Predictors
cat("\n=== Fitting Model 2 (Full main effects: all 8 predictors) ===\n")
m2 <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement  * Cement  +
              bSlag    * Slag    +
              bFlyash  * Flyash  +
              bWater   * Water   +
              bSP      * SP      +
              bCA      * CA      +
              bFA      * FA      +
              bLogAge  * LogAge,
    alpha   ~ dnorm(0, 0.5),
    bCement ~ dnorm(0, 0.5),
    bSlag   ~ dnorm(0, 0.5),
    bFlyash ~ dnorm(0, 0.5),
    bWater  ~ dnorm(0, 0.5),
    bSP     ~ dnorm(0, 0.5),
    bCA     ~ dnorm(0, 0.5),
    bFA     ~ dnorm(0, 0.5),
    bLogAge ~ dnorm(0, 0.5),
    sigma   ~ dexp(1)
  ),
  data = d
)

cat("\n--- Model 2 Posterior Summary ---\n")
print(precis(m2))


# MODEL 3: Main Effects + Water-to-Cement Ratio
cat("\n=== Fitting Model 3 (Main effects + W/C ratio) ===\n")
m3 <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement  * Cement  +
              bSlag    * Slag    +
              bFlyash  * Flyash  +
              bWater   * Water   +
              bSP      * SP      +
              bCA      * CA      +
              bFA      * FA      +
              bLogAge  * LogAge  +
              bWC      * WC,
    alpha   ~ dnorm(0, 0.5),
    bCement ~ dnorm(0, 0.5),
    bSlag   ~ dnorm(0, 0.5),
    bFlyash ~ dnorm(0, 0.5),
    bWater  ~ dnorm(0, 0.5),
    bSP     ~ dnorm(0, 0.5),
    bCA     ~ dnorm(0, 0.5),
    bFA     ~ dnorm(0, 0.5),
    bLogAge ~ dnorm(0, 0.5),
    bWC     ~ dnorm(0, 0.5),
    sigma   ~ dexp(1)
  ),
  data = d
)
cat("\n--- Model 3 Posterior Summary ---\n")
print(precis(m3))


# MODEL 4: Main Effects + Quadratic Log-Age
cat("\n=== Fitting Model 4 (Main effects + quadratic log-age) ===\n")
d$LogAge2 <- d$LogAge^2   # add squared term

m4 <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement  * Cement  +
              bSlag    * Slag    +
              bFlyash  * Flyash  +
              bWater   * Water   +
              bSP      * SP      +
              bCA      * CA      +
              bFA      * FA      +
              bLogAge  * LogAge  +
              bLogAge2 * LogAge2,
    alpha    ~ dnorm(0, 0.5),
    bCement  ~ dnorm(0, 0.5),
    bSlag    ~ dnorm(0, 0.5),
    bFlyash  ~ dnorm(0, 0.5),
    bWater   ~ dnorm(0, 0.5),
    bSP      ~ dnorm(0, 0.5),
    bCA      ~ dnorm(0, 0.5),
    bFA      ~ dnorm(0, 0.5),
    bLogAge  ~ dnorm(0, 0.5),
    bLogAge2 ~ dnorm(0, 0.5),
    sigma    ~ dexp(1)
  ),
  data = d
)

cat("\n--- Model 4 Posterior Summary ---\n")
print(precis(m4))


# SECTION 6 – MODEL COMPARISON (WAIC & PSIS)
cat("\n=== WAIC Model Comparison ===\n")
compare_waic <- compare(m1, m2, m3, m4, func = WAIC)
print(compare_waic)

cat("\n=== PSIS Model Comparison ===\n")
compare_psis <- compare(m1, m2, m3, m4, func = PSIS)
print(compare_psis)

# Plot WAIC comparison 
plot(compare_waic,
     main = "WAIC Model Comparison\n(lower = better out-of-sample prediction)")

# Model M2 
best_quap <- m2 
cat("\n>>> Best quap model selected: Model 2 (Full main effects)\n")


# SECTION 7 – FULL MCMC SAMPLING WITH ulam 
cat("\n=== Fitting Best Model via MCMC (ulam) ===\n")
cat("Running 4 chains × 2000 iterations (1000 warmup + 1000 sampling)...\n")
cat("This may take 1–5 minutes depending on your hardware.\n\n")

start_time <- proc.time()

m2_ulam <- ulam(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement  * Cement  +
              bSlag    * Slag    +
              bFlyash  * Flyash  +
              bWater   * Water   +
              bSP      * SP      +
              bCA      * CA      +
              bFA      * FA      +
              bLogAge  * LogAge,
    alpha   ~ dnorm(0, 0.5),
    bCement ~ dnorm(0, 0.5),
    bSlag   ~ dnorm(0, 0.5),
    bFlyash ~ dnorm(0, 0.5),
    bWater  ~ dnorm(0, 0.5),
    bSP     ~ dnorm(0, 0.5),
    bCA     ~ dnorm(0, 0.5),
    bFA     ~ dnorm(0, 0.5),
    bLogAge ~ dnorm(0, 0.5),
    sigma   ~ dexp(1)
  ),
  data    = d,
  chains  = 4,
  cores   = 4,        # parallel chains; reduce to 1 if single-core
  iter    = 2000,     # total iterations per chain (1000 warmup + 1000 sampling)
  warmup  = 1000,
  log_lik = TRUE      # needed for WAIC/PSIS post-hoc
)

elapsed <- proc.time() - start_time
cat("\n>>> MCMC runtime:", round(elapsed["elapsed"], 1), "seconds\n\n")


# SECTION 8 – MCMC DIAGNOSTICS
cat("=== MCMC Posterior Summary (ulam) ===\n")
print(precis(m2_ulam, depth = 1))

# 8.1  Rhat and n_eff 

post_diag <- precis(m2_ulam, depth = 1)
cat("\n=== Convergence Diagnostics ===\n")
cat("All Rhat values (should all be ≈ 1.00):\n")
print(round(post_diag[, "Rhat4"], 4))

cat("\nEffective sample sizes (n_eff):\n")
print(round(post_diag[, "n_eff"], 0))

# 8.2  Trace plots 
# Healthy chains look like a "fuzzy caterpillar" – well-mixed, no drifts

posterior_samples <- extract.samples(m2_ulam)

param_names <- c("alpha","bCement","bSlag","bFlyash","bWater",
                 "bSP","bCA","bFA","bLogAge","sigma")

# Plot trace for all parameters (one page)
par(mfrow = c(5, 2), mar = c(3, 3, 2, 1))
for (p in param_names) {
  samples_mat <- as.matrix(posterior_samples[[p]])
  matplot(samples_mat, type = "l", lty = 1, lwd = 0.5,
          col = adjustcolor(c("#2E86AB","#E84855","#F4A261","#2D6A4F"), alpha = 0.7),
          main = paste("Trace:", p), xlab = "Iteration", ylab = p,
          cex.main = 0.9)
}
par(mfrow = c(1, 1))

#8.3  Rank histograms (trank plots) – check chain mixing 
trankplot(m2_ulam, pars = param_names,
          main = "Rank Histogram – Chain Mixing Diagnostics")

# 
# SECTION 9 – POSTERIOR DISTRIBUTIONS & CREDIBLE INTERVALS
# 9.1  Forest plot of all coefficients (quap vs. ulam) 


extract_ci <- function(model_precis, label) {
  df <- as.data.frame(model_precis)
  df$param  <- rownames(df)
  df$model  <- label
  df
}

ci_quap <- extract_ci(precis(best_quap),   "quap (M2)")
ci_ulam <- extract_ci(precis(m2_ulam),     "ulam (M2)")

ci_all <- bind_rows(ci_quap, ci_ulam) %>%
  filter(param != "alpha", param != "sigma")  # focus on regression coefficients

p_forest <- ggplot(ci_all,
                   aes(x = mean, y = param, color = model,
                       xmin = `5.5%`, xmax = `94.5%`)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  geom_errorbarh(height = 0.25, linewidth = 1.2,
                 position = position_dodge(width = 0.5)) +
  geom_point(size = 3, position = position_dodge(width = 0.5)) +
  scale_color_manual(values = c("#2E86AB","#E84855")) +
  scale_y_discrete(labels = c(bCement  = "Cement",
                               bSlag    = "Blast Furnace Slag",
                               bFlyash  = "Fly Ash",
                               bWater   = "Water",
                               bSP      = "Superplasticizer",
                               bCA      = "Coarse Aggregate",
                               bFA      = "Fine Aggregate",
                               bLogAge  = "log(Age)")) +
  labs(title    = "Posterior Coefficients: quap vs. ulam",
       subtitle = "Points = posterior mean; bars = 89% credible interval",
       x = "Standardised Coefficient",
       y = "Predictor",
       color = "Method") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "top")

print(p_forest)

#9.2  Posterior density plots for key parameters
post <- extract.samples(m2_ulam)

key_params <- c("bCement","bLogAge","bWater","bSP","bSlag","bFlyash")
param_labels <- c("Cement","log(Age)","Water","Superplasticizer",
                  "Blast Furnace Slag","Fly Ash")

post_df <- do.call(rbind, lapply(seq_along(key_params), function(i) {
  data.frame(param = param_labels[i],
             value = post[[key_params[i]]])
}))

p_density <- ggplot(post_df, aes(x = value, fill = param)) +
  geom_density(alpha = 0.65, color = NA) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "black") +
  facet_wrap(~param, scales = "free") +
  scale_fill_viridis_d(guide = "none") +
  labs(title    = "Posterior Distributions of Key Regression Coefficients",
       subtitle = "Vertical dashed line at zero (no effect)",
       x = "Standardised Coefficient Value", y = "Density") +
  theme_minimal(base_size = 11)

print(p_density)

# 9.3  Credible interval summary table (back-transformed) 
# To interpret on the original MPa scale, we multiply by SD(strength)
sd_strength <- sd(raw$strength)
mean_strength <- mean(raw$strength)

post_summary <- precis(m2_ulam, depth = 1, prob = 0.89)
cat("\n=== 89% Credible Intervals (Standardised Scale) ===\n")
print(post_summary)

cat("\n=== Effect Size on Original MPa Scale (1 SD change in predictor) ===\n")
coef_names <- c("bCement","bSlag","bFlyash","bWater","bSP","bCA","bFA","bLogAge")
for (cn in coef_names) {
  pm  <- mean(post[[cn]]) * sd_strength
  plo <- quantile(post[[cn]], 0.055) * sd_strength
  phi <- quantile(post[[cn]], 0.945) * sd_strength
  cat(sprintf("  %-12s:  mean = %+6.2f MPa  [89%% CI: %+.2f, %+.2f]\n",
              cn, pm, plo, phi))
}


# SECTION 10 – POSTERIOR PREDICTIVE CHECK

# 10.1  Simulate predicted values
n_post   <- 500
post_idx <- sample(1:nrow(post$alpha), n_post)

# Predicted mean strength for each observation (on standardised scale)
mu_pred <- sapply(post_idx, function(i) {
  post$alpha[i]   +
  post$bCement[i] * d$Cement  +
  post$bSlag[i]   * d$Slag    +
  post$bFlyash[i] * d$Flyash  +
  post$bWater[i]  * d$Water   +
  post$bSP[i]     * d$SP      +
  post$bCA[i]     * d$CA      +
  post$bFA[i]     * d$FA      +
  post$bLogAge[i] * d$LogAge
})

# Posterior mean prediction per observation
mu_mean <- rowMeans(mu_pred)
mu_pi   <- apply(mu_pred, 1, function(x) quantile(x, c(0.055, 0.945)))

# Back-transform to MPa
S_obs  <- d$S
S_pred <- mu_mean

#10.2  Observed vs. Predicted (standardised) 
ppc_df <- data.frame(observed = S_obs, predicted = S_pred)

p_ppc1 <- ggplot(ppc_df, aes(x = observed, y = predicted)) +
  geom_point(alpha = 0.25, color = "#2E86AB", size = 1) +
  geom_abline(slope = 1, intercept = 0, color = "#E84855",
              linewidth = 1, linetype = "dashed") +
  labs(title    = "Posterior Predictive Check – Observed vs. Predicted",
       subtitle = "Points close to the red diagonal = good calibration",
       x = "Observed Strength (standardised)",
       y = "Predicted Strength (standardised)") +
  theme_minimal(base_size = 13)

print(p_ppc1)

# 10.3  Residual analysis 
resid_df <- data.frame(
  fitted   = S_pred,
  residual = S_obs - S_pred
)

p_resid <- ggplot(resid_df, aes(x = fitted, y = residual)) +
  geom_point(alpha = 0.25, color = "#2E86AB", size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed",
             color = "#E84855", linewidth = 1) +
  geom_smooth(method = "loess", se = FALSE, color = "#F4A261", linewidth = 1) +
  labs(title    = "Residual Plot",
       subtitle = "No pattern in residuals = well-specified mean function",
       x = "Fitted Value (standardised)",
       y = "Residual (standardised)") +
  theme_minimal(base_size = 13)

print(p_resid)

# 10.4  PPC density overlay (replicated vs. observed)
n_rep <- 200
y_rep <- sapply(sample(seq_len(nrow(post$alpha)), n_rep), function(i) {
  mu_i <- post$alpha[i]   +
          post$bCement[i] * d$Cement  +
          post$bSlag[i]   * d$Slag    +
          post$bFlyash[i] * d$Flyash  +
          post$bWater[i]  * d$Water   +
          post$bSP[i]     * d$SP      +
          post$bCA[i]     * d$CA      +
          post$bFA[i]     * d$FA      +
          post$bLogAge[i] * d$LogAge
  rnorm(length(mu_i), mu_i, post$sigma[i])
})

# bayesplot PPC overlay
color_scheme_set("brightblue")
p_dens_overlay <- ppc_dens_overlay(
  y    = as.vector(d$S),
  yrep = t(y_rep)
) +
  labs(title    = "Posterior Predictive Density Overlay",
       subtitle = "Blue lines = replicated datasets; dark line = observed data",
       x = "Standardised Compressive Strength") +
  theme_minimal(base_size = 12)

print(p_dens_overlay)

# ---- 10.5  PPC test statistics: mean and SD ---------------------------------
p_ppc_mean <- ppc_stat(as.vector(d$S), t(y_rep), stat = "mean") +
  labs(title = "PPC – Mean of Replicated vs. Observed") +
  theme_minimal(base_size = 12)

p_ppc_sd <- ppc_stat(as.vector(d$S), t(y_rep), stat = "sd") +
  labs(title = "PPC – SD of Replicated vs. Observed") +
  theme_minimal(base_size = 12)

grid.arrange(p_ppc_mean, p_ppc_sd, ncol = 2)


# SECTION 11 – SENSITIVITY ANALYSIS (Prior Sensitivity)

cat("\n=== Sensitivity Analysis: Narrow Prior beta ~ N(0, 0.2) ===\n")
m2_narrow <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement * Cement + bSlag * Slag + bFlyash * Flyash +
              bWater  * Water  + bSP   * SP   + bCA     * CA     +
              bFA     * FA     + bLogAge * LogAge,
    alpha   ~ dnorm(0, 0.5),
    bCement ~ dnorm(0, 0.2),     # narrower: strong regularisation
    bSlag   ~ dnorm(0, 0.2),
    bFlyash ~ dnorm(0, 0.2),
    bWater  ~ dnorm(0, 0.2),
    bSP     ~ dnorm(0, 0.2),
    bCA     ~ dnorm(0, 0.2),
    bFA     ~ dnorm(0, 0.2),
    bLogAge ~ dnorm(0, 0.2),
    sigma   ~ dexp(1)
  ),
  data = d
)

cat("\n=== Sensitivity Analysis: Wide Prior beta ~ N(0, 1.0) ===\n")
m2_wide <- quap(
  alist(
    S      ~ dnorm(mu, sigma),
    mu     <- alpha +
              bCement * Cement + bSlag * Slag + bFlyash * Flyash +
              bWater  * Water  + bSP   * SP   + bCA     * CA     +
              bFA     * FA     + bLogAge * LogAge,
    alpha   ~ dnorm(0, 0.5),
    bCement ~ dnorm(0, 1.0),     # wider: more diffuse, less regularisation
    bSlag   ~ dnorm(0, 1.0),
    bFlyash ~ dnorm(0, 1.0),
    bWater  ~ dnorm(0, 1.0),
    bSP     ~ dnorm(0, 1.0),
    bCA     ~ dnorm(0, 1.0),
    bFA     ~ dnorm(0, 1.0),
    bLogAge ~ dnorm(0, 1.0),
    sigma   ~ dexp(1)
  ),
  data = d
)

# Compare all three prior specifications for key parameters
coefs_sensitivity <- bind_rows(
  data.frame(precis(best_quap),   param = rownames(precis(best_quap)),   prior = "N(0, 0.5) [Chosen]"),
  data.frame(precis(m2_narrow),   param = rownames(precis(m2_narrow)),   prior = "N(0, 0.2) [Narrow]"),
  data.frame(precis(m2_wide),     param = rownames(precis(m2_wide)),     prior = "N(0, 1.0) [Wide]")
) %>% filter(!param %in% c("alpha","sigma"))

p_sensitivity <- ggplot(coefs_sensitivity,
                        aes(x = mean, y = param, color = prior,
                            xmin = `5.5%`, xmax = `94.5%`)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  geom_errorbarh(height = 0.3, linewidth = 1.1,
                 position = position_dodge(width = 0.7)) +
  geom_point(size = 2.5, position = position_dodge(width = 0.7)) +
  scale_color_manual(values = c("#2E86AB","#E84855","#2D6A4F")) +
  labs(title    = "Prior Sensitivity Analysis",
       subtitle = "89% Credible Intervals across three prior specifications",
       x = "Standardised Coefficient", y = "Predictor", color = "Prior") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "top")

print(p_sensitivity)


# SECTION 12 – MARGINAL EFFECT PLOTS (Best Model)

plot_marginal <- function(param_name, x_label, model_samples,
                          x_range = seq(-2.5, 2.5, length.out = 100)) {

  other_params <- setdiff(c("Cement","Slag","Flyash","Water",
                             "SP","CA","FA","LogAge"), param_name)

  mu_samples <- sapply(x_range, function(xv) {
    mu_vec <- model_samples$alpha
    for (op in other_params) {
      b_name <- paste0("b", op)
      mu_vec <- mu_vec + model_samples[[b_name]] * 0   # all others at mean
    }
    b_name <- paste0("b", param_name)
    mu_vec + model_samples[[b_name]] * xv
  })

  mu_mean <- colMeans(mu_samples)
  mu_lo   <- apply(mu_samples, 2, function(x) quantile(x, 0.055))
  mu_hi   <- apply(mu_samples, 2, function(x) quantile(x, 0.945))

  # Back-transform to MPa
  data.frame(
    x       = x_range * sd(raw[[tolower(param_name)]],
                            na.rm = TRUE) + mean(raw[[tolower(param_name)]],
                                                  na.rm = TRUE),
    mu      = mu_mean  * sd_strength + mean_strength,
    mu_lo   = mu_lo    * sd_strength + mean_strength,
    mu_hi   = mu_hi    * sd_strength + mean_strength,
    predictor = x_label
  )
}

# Note: for LogAge, back-transform x to original age units
post2 <- extract.samples(m2_ulam)

# Cement marginal effect
marg_cement <- data.frame(
  x       = seq(-2.5, 2.5, length.out = 100) * sd(raw$cement) + mean(raw$cement),
  mu      = (mean(post2$alpha) + mean(post2$bCement) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_lo   = (quantile(post2$alpha, 0.055) + quantile(post2$bCement, 0.055) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_hi   = (quantile(post2$alpha, 0.945) + quantile(post2$bCement, 0.945) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  predictor = "Cement (kg/m³)"
)

# Log-Age marginal effect
log_age_seq <- seq(log(1), log(365), length.out = 100)
log_age_std <- (log_age_seq - mean(log(raw$age))) / sd(log(raw$age))

marg_age <- data.frame(
  x       = exp(log_age_seq),   # back to days
  mu      = (mean(post2$alpha) + mean(post2$bLogAge) * log_age_std) *
              sd_strength + mean_strength,
  mu_lo   = (quantile(post2$alpha, 0.055) + quantile(post2$bLogAge, 0.055) *
               log_age_std) * sd_strength + mean_strength,
  mu_hi   = (quantile(post2$alpha, 0.945) + quantile(post2$bLogAge, 0.945) *
               log_age_std) * sd_strength + mean_strength,
  predictor = "Age (days)"
)

# Water marginal effect
marg_water <- data.frame(
  x       = seq(-2.5, 2.5, length.out = 100) * sd(raw$water) + mean(raw$water),
  mu      = (mean(post2$alpha) + mean(post2$bWater) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_lo   = (quantile(post2$alpha, 0.055) + quantile(post2$bWater, 0.055) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_hi   = (quantile(post2$alpha, 0.945) + quantile(post2$bWater, 0.945) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  predictor = "Water (kg/m³)"
)

# Superplasticizer marginal effect
marg_sp <- data.frame(
  x       = seq(-2.5, 2.5, length.out = 100) * sd(raw$superplast) + mean(raw$superplast),
  mu      = (mean(post2$alpha) + mean(post2$bSP) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_lo   = (quantile(post2$alpha, 0.055) + quantile(post2$bSP, 0.055) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  mu_hi   = (quantile(post2$alpha, 0.945) + quantile(post2$bSP, 0.945) *
               seq(-2.5, 2.5, length.out = 100)) * sd_strength + mean_strength,
  predictor = "Superplasticizer (kg/m³)"
)

# Combine and plot
marg_all <- bind_rows(marg_cement, marg_age, marg_water, marg_sp)

p_marginal <- ggplot(marg_all, aes(x = x)) +
  geom_ribbon(aes(ymin = mu_lo, ymax = mu_hi), fill = "#2E86AB", alpha = 0.25) +
  geom_line(aes(y = mu), color = "#2E86AB", linewidth = 1.2) +
  facet_wrap(~predictor, scales = "free_x", ncol = 2) +
  labs(title    = "Marginal Effect Plots (Other Predictors at Mean)",
       subtitle = "Shaded band = 89% credible interval; line = posterior mean",
       x = "Predictor Value",
       y = "Predicted Strength (MPa)") +
  theme_minimal(base_size = 11)

print(p_marginal)


# SECTION 13 – FINAL SUMMARY TABLE

cat("\n")
cat("============================================================\n")
cat("       FINAL RESULTS SUMMARY – BEST MODEL (ulam M2)        \n")
cat("============================================================\n")
cat("\nModel:  S_i ~ Normal(mu_i, sigma)\n")
cat("mu_i  = alpha + sum_j(beta_j * X_j)\n")
cat("\nAll predictors standardised. Strength also standardised (S).\n")
cat("\nPriors:\n")
cat("  alpha, beta_j ~ Normal(0, 0.5)\n")
cat("  sigma         ~ Exponential(1)\n\n")
print(precis(m2_ulam, depth = 1, prob = 0.89))
cat("\n")
cat("MCMC: 4 chains × 1000 post-warmup samples = 4000 total draws\n")
cat("Runtime:", round(elapsed["elapsed"], 1), "seconds\n")
cat("\nEffect sizes (MPa per 1-SD increase in predictor):\n")
for (cn in coef_names) {
  pm  <- mean(post2[[cn]]) * sd_strength
  plo <- quantile(post2[[cn]], 0.055) * sd_strength
  phi <- quantile(post2[[cn]], 0.945) * sd_strength
  cat(sprintf("  %-12s:  %+6.2f MPa  [89%% CI: %+.2f, %+.2f]\n",
              cn, pm, plo, phi))
}

# END OF SCRIPT
