# ==========================================
# ISC using OSF Pairwise Method
# With Horizontal, Vertical, and Pupil Size
# ==========================================

library(tidyverse)
library(zoo)

# -------------------------------
# 1. Read dataset
# -------------------------------

data <- read_csv("/Users/amritajain/Downloads/fr1_42_clean.csv")

# -------------------------------
# 2. Clean + format columns
# -------------------------------

data <- data %>%
  mutate(
    AVERAGE_GAZE_X_BIN = readr::parse_number(as.character(AVERAGE_GAZE_X_BIN)),
    AVERAGE_GAZE_Y_BIN = readr::parse_number(as.character(AVERAGE_GAZE_Y_BIN)),
    AVERAGE_PUPIL_SIZE_BIN = readr::parse_number(as.character(AVERAGE_PUPIL_SIZE_BIN))
  ) %>%
  select(
    RECORDING_SESSION_LABEL,
    BIN_INDEX,
    AVERAGE_GAZE_X_BIN,
    AVERAGE_GAZE_Y_BIN,
    AVERAGE_PUPIL_SIZE_BIN
  ) %>%
  rename(
    subject = RECORDING_SESSION_LABEL,
    bin = BIN_INDEX,
    Horizontal = AVERAGE_GAZE_X_BIN,
    Vertical = AVERAGE_GAZE_Y_BIN,
    Pupil = AVERAGE_PUPIL_SIZE_BIN
  )
# -------------------------------
# 3. Sort data
# -------------------------------

data <- data %>%
  arrange(subject, bin)

# -------------------------------
# 4. ISC function (pairwise bin matching)
# -------------------------------

get_ISC_single_video <- function(data) {
  
  subjects <- unique(data$subject)
  n_subs <- length(subjects)
  
  # Initialize matrices
  resHor <- matrix(NA, n_subs, n_subs)
  resVer <- matrix(NA, n_subs, n_subs)
  resPup <- matrix(NA, n_subs, n_subs)
  
  colnames(resHor) <- subjects
  rownames(resHor) <- subjects
  
  colnames(resVer) <- subjects
  rownames(resVer) <- subjects
  
  colnames(resPup) <- subjects
  rownames(resPup) <- subjects
  
  # Loop over subject pairs
  for (i in 1:n_subs) {
    for (j in 1:n_subs) {
      
      sub_i <- subjects[i]
      sub_j <- subjects[j]
      
      data_i <- data %>% filter(subject == sub_i)
      data_j <- data %>% filter(subject == sub_j)
      
      # Match by bin index
      merged <- inner_join(data_i, data_j, by = "bin",
                           suffix = c("_i", "_j"))
      
      # Compute correlations using only shared bins
      resHor[i, j] <- cor(
        merged$Horizontal_i,
        merged$Horizontal_j,
        use = "pairwise.complete.obs"
      )
      
      resVer[i, j] <- cor(
        merged$Vertical_i,
        merged$Vertical_j,
        use = "pairwise.complete.obs"
      )
      
      resPup[i, j] <- cor(
        merged$Pupil_i,
        merged$Pupil_j,
        use = "pairwise.complete.obs"
      )
    }
  }
  
  diag(resHor) <- NA
  diag(resVer) <- NA
  diag(resPup) <- NA
  
  aveHorR <- rowMeans(resHor, na.rm = TRUE)
  aveVerR <- rowMeans(resVer, na.rm = TRUE)
  avePupR <- rowMeans(resPup, na.rm = TRUE)
  
  return(list(
    aveHorR = aveHorR,
    aveVerR = aveVerR,
    avePupR = avePupR,
    subjects = subjects
  ))
}

# -------------------------------
# 5. Run ISC
# -------------------------------

ISC_result <- get_ISC_single_video(data)

# -------------------------------
# 6. Final ISC table
# -------------------------------

meanISC_all <- rowMeans(
  cbind(
    ISC_result$aveHorR,
    ISC_result$aveVerR,
    ISC_result$avePupR
  ),
  na.rm = TRUE
)

ISC_table <- data.frame(
  subject = ISC_result$subjects,
  ISC_Horizontal = ISC_result$aveHorR,
  ISC_Vertical = ISC_result$aveVerR,
  ISC_Pupil = ISC_result$avePupR,
  ISC_Mean = meanISC_all
)

print(ISC_table)

# -------------------------------
# 7. Group Mean ISC
# -------------------------------

cat("\nGroup Mean ISC (Hor+Ver+Pupil):",
    mean(meanISC_all, na.rm = TRUE), "\n")

# -------------------------------
# 8. Save ISC table
# -------------------------------

write_csv(
  ISC_table,
  "/Users/amritajain/Downloads/fr1_ISC_table_results.csv"
)

# -------------------------------
# 9. Save Group Mean ISC
# -------------------------------

group_mean_value <- mean(meanISC_all, na.rm = TRUE)

group_mean_df <- data.frame(
  Metric = "Group Mean ISC (Hor+Ver+Pupil)",
  Value = group_mean_value
)

write_csv(
  group_mean_df,
  "/Users/amritajain/Downloads/fr1_ISC_group_mean.csv"
)