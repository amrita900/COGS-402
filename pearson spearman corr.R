library(tidyverse)

# ── Load data ─────────────────────────────────────────────
enjoy <- read_csv("/Users/amritajain/Downloads/neg_affect.csv", show_col_types = FALSE)

fr   <- read_csv("/Users/amritajain/Downloads/frISC_results.csv", show_col_types = FALSE)   %>% mutate(clip = "First Reformed")
grav <- read_csv("/Users/amritajain/Downloads/gravISC_results.csv", show_col_types = FALSE) %>% mutate(clip = "Gravity")
whip <- read_csv("/Users/amritajain/Downloads/whipISC_results.csv", show_col_types = FALSE) %>% mutate(clip = "Whiplash")

# ── Combine ISC data ──────────────────────────────────────
isc <- bind_rows(fr, grav, whip)

# ── Merge with enjoyment ──────────────────────────────────
df <- isc %>%
  inner_join(enjoy, by = "subject")

# ── Function for correlations ─────────────────────────────
get_cor_stats <- function(data) {
  pearson  <- cor.test(data$ISC_Mean, data$neg_affect, method = "pearson")
  spearman <- cor.test(data$ISC_Mean, data$neg_affect, method = "spearman")
  
  tibble(
    n = nrow(data),
    pearson_r = pearson$estimate,
    pearson_p = pearson$p.value,
    spearman_rho = spearman$estimate,
    spearman_p = spearman$p.value
  )
}

# ── Per-movie correlations ────────────────────────────────
cor_results <- df %>%
  group_by(clip) %>%
  group_modify(~ get_cor_stats(.x)) %>%
  ungroup()

# ── Overall correlations ──────────────────────────────────
overall_results <- get_cor_stats(df) %>%
  mutate(clip = "All")

final_results <- bind_rows(cor_results, overall_results)

# ── Save results ──────────────────────────────────────────
write_csv(final_results, "/Users/amritajain/Downloads/isc_neg_affect_correlations.csv")

# ── SCATTER PLOT (all movies) ─────────────────────────────
p1 <- ggplot(df, aes(x = ISC_Mean, y = neg_affect, color = clip)) +
  geom_point(size = 3, alpha = 0.8) +
  geom_smooth(method = "lm", se = TRUE) +
  labs(
    title = "ISC vs Lack of Interests (All Movies)",
    x = "ISC (Mean)",
    y = "Lack of Interests"
  ) +
  theme_minimal()

# Save plot
ggsave("/Users/amritajain/Downloads/isc_vs_neg_affect_all.png", p1, width = 7, height = 5)

# ── FACETED PLOT (per movie) ──────────────────────────────
p2 <- ggplot(df, aes(x = ISC_Mean, y = neg_affect)) +
  geom_point(size = 3, alpha = 0.8) +
  geom_smooth(method = "lm", se = TRUE) +
  facet_wrap(~clip) +
  labs(
    title = "ISC vs Lack of Interests by Movie",
    x = "ISC (Mean)",
    y = "Lack of Interests"
  ) +
  theme_minimal()

# Save plot
ggsave("/Users/amritajain/Downloads/isc_vs_neg_affect_by_movie.png", p2, width = 8, height = 5)

# Also print in RStudio
print(p1)
print(p2)