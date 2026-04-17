library(dplyr)
library(readr)
library(stringr)

# ── FILE PATHS ─────────────────────────────────────────────
file1 <- "/Users/amritajain/Downloads/whip1_42ms.csv"
file2 <- "/Users/amritajain/Downloads/whip2_42ms.csv"
file3 <- "/Users/amritajain/Downloads/whip3_42ms.csv"
exclusion_file <- "/Users/amritajain/Downloads/exclusions.csv"

# ── LOAD DATA ─────────────────────────────────────────────
df1 <- read_csv(file1)
df2 <- read_csv(file2)
df3 <- read_csv(file3)

exclusions <- read_csv(exclusion_file)

# Assuming exclusions file has a column with participant IDs
excluded_ids <- exclusions$excludeID  # adjust if column name differs

# ── COMBINE FILES ─────────────────────────────────────────
df <- bind_rows(df1, df2, df3)

# ── CLEAN + SELECT VARIABLES ──────────────────────────────
df_clean <- df %>%
  
  # Select and rename columns
  select(
    pid = RECORDING_SESSION_LABEL,
    trial = TRIAL_INDEX,
    bin = BIN_INDEX,
    x = AVERAGE_GAZE_X_BIN,
    y = AVERAGE_GAZE_Y_BIN,
    pupil = AVERAGE_PUPIL_SIZE_BIN
  ) %>%
  
  # Convert "." to NA ONLY in relevant columns
  mutate(
    x = na_if(x, "."),
    y = na_if(y, "."),
    pupil = na_if(pupil, ".")
  ) %>%
  
  # Clean participant ID
  mutate(
    pid = str_remove(pid, "^sub_"),
    pid = as.numeric(pid)
  ) %>%
  
  # Convert columns to numeric
  mutate(
    trial = as.numeric(trial),
    bin = as.numeric(bin),
    x = as.numeric(x),
    y = as.numeric(y),
    pupil = as.numeric(pupil)
  ) %>%
  
  # Remove excluded participants
  filter(!pid %in% excluded_ids) %>%
  
  # Optional: create completeness flag
  mutate(
    completed_bin = ifelse(
      !is.na(x) & !is.na(y) & !is.na(pupil),
      1, 0
    )
  ) %>%
  
  # Arrange nicely
  arrange(pid, trial, bin)

# ── SAVE OUTPUT ───────────────────────────────────────────
write_csv(df_clean, "~/Downloads/whipcombined_cleaned_data.csv")

# ── QUICK CHECK ───────────────────────────────────────────
print(df_clean)