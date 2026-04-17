library(tidyverse)

# Load and combine
fr   <- read_csv("/Users/amritajain/Downloads/frISC_results.csv")   %>% mutate(Movie = "First Reformed")
grav <- read_csv("/Users/amritajain/Downloads/gravISC_results.csv") %>% mutate(Movie = "Gravity")
whip <- read_csv("/Users/amritajain/Downloads/whipISC_results.csv") %>% mutate(Movie = "Whiplash")

df <- bind_rows(fr, grav, whip) %>%
  mutate(Movie = factor(Movie, levels = c("First Reformed", "Gravity", "Whiplash")))

# Summary stats
means <- df %>%
  group_by(Movie) %>%
  summarise(M = mean(ISC_Mean), N = n(), SD = sd(ISC_Mean))

# Print stats to check
print(means)

# Plot
ggplot(df, aes(x = ISC_Mean, fill = Movie)) +
  geom_histogram(binwidth = 0.01, color = "white", alpha = 0.9) +
  geom_vline(data = means, aes(xintercept = M),
             linetype = "dashed", linewidth = 0.8, color = "black") +
  geom_text(data = means,
            aes(x = Inf, y = Inf,
                label = paste0("N=", N, 
                               "\nM=", round(M, 3), 
                               "\nSD=", round(SD, 3))),
            hjust = 1.1, vjust = 1.3, size = 3.5, inherit.aes = FALSE) +
  facet_wrap(~Movie, ncol = 1, scales = "free_y") +
  scale_fill_manual(values = c(
    "First Reformed" = "#5B9BD5",
    "Gravity"        = "#C0392B",
    "Whiplash"       = "#27AE60"
  )) +
  labs(
    title = "Gaze Synchrony (ISC) Distribution by Movie",
    subtitle = "Dashed line = mean",
    x = "Synchrony (ISC)",
    y = "Count"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "none",
    strip.background = element_rect(fill = "grey85", color = NA),
    strip.text = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

ggsave("/Users/amritajain/Downloads/ISC_distribution_by_movie.png",
       width = 7, height = 7, dpi = 300)