library(tidyverse)

# Load files - adjust paths as needed
fr1 <- read_csv("/Users/amritajain/Downloads/frgmm_results_1.csv") %>% mutate(movie = "First Reformed", segment = 1)
fr2 <- read_csv("/Users/amritajain/Downloads/frgmm_results_2.csv") %>% mutate(movie = "First Reformed", segment = 2)
fr3 <- read_csv("/Users/amritajain/Downloads/frgmm_results_3.csv") %>% mutate(movie = "First Reformed", segment = 3)

g1  <- read_csv("/Users/amritajain/Downloads/gravgmm_results_1.csv") %>% mutate(movie = "Gravity", segment = 1)
g2  <- read_csv("/Users/amritajain/Downloads/gravgmm_results_2.csv") %>% mutate(movie = "Gravity", segment = 2)
g3  <- read_csv("/Users/amritajain/Downloads/gravgmm_results_3.csv") %>% mutate(movie = "Gravity", segment = 3)

w1  <- read_csv("/Users/amritajain/Downloads/whipgmm_results_1.csv") %>% mutate(movie = "Whiplash", segment = 1)
w2  <- read_csv("/Users/amritajain/Downloads/whipgmm_results_2.csv") %>% mutate(movie = "Whiplash", segment = 2)
w3  <- read_csv("/Users/amritajain/Downloads/whipgmm_results_3.csv") %>% mutate(movie = "Whiplash", segment = 3)

# Combine all
df <- bind_rows(fr1, fr2, fr3, g1, g2, g3, w1, w2, w3)

# --- 1. Visual check of normality ---
ggplot(df, aes(x = entropy, fill = movie)) +
  geom_histogram(bins = 50, alpha = 0.6, position = "identity") +
  facet_wrap(~movie) +
  theme_minimal()

# --- 2. Kruskal-Wallis test ---
kruskal.test(entropy ~ movie, data = df)

# --- 3. Pairwise Dunn test with Bonferroni correction ---
dunn.test(df$entropy, df$movie, method = "bonferroni")

# --- 4. Summary stats ---
df %>%
  group_by(movie) %>%
  summarise(
    mean_entropy   = mean(entropy),
    sd_entropy     = sd(entropy),
    median_entropy = median(entropy),
    n = n()
  )