# ==========================================
# ISC using OSF Pairwise Method
# Single Video – Using BIN_INDEX
# ==========================================

library(tidyverse)
library(zoo)

# -------------------------------
# 1. Read your dataset
# -------------------------------

data <- read_delim("test(in) - test(in).csv", delim = "\t")

# Keep only required columns
data <- data %>%
  select(
    RECORDING_SESSION_LABEL,
    BIN_INDEX,
    AVERAGE_GAZE_X_BIN,
    AVERAGE_GAZE_Y_BIN
  ) %>%
  rename(
    subject = RECORDING_SESSION_LABEL,
    bin = BIN_INDEX,
    Horizontal = AVERAGE_GAZE_X_BIN,
    Vertical = AVERAGE_GAZE_Y_BIN
  )

# -------------------------------
# 2. Make sure data is sorted
# -------------------------------

data <- data %>%
  arrange(subject, bin)

# -------------------------------
# 3. Find minimum bin length
#    (like their min_rows_v1_)
# -------------------------------

min_bins <- data %>%
  group_by(subject) %>%
  summarise(n = n()) %>%
  summarise(min_n = min(n)) %>%
  pull(min_n)

cat("Minimum bins across subjects:", min_bins, "\n")
# -------------------------------
# 4. Create ISC Function (FIXED)
# -------------------------------

get_ISC_single_video <- function(data, minlength) {
  
  subjects <- unique(data$subject)
  
  hor_list <- list()
  ver_list <- list()
  
  for (sub in subjects) {
    
    sub_data <- data %>%
      filter(subject == sub) %>%
      arrange(bin) %>%
      slice(1:minlength)
    
    hor_list[[sub]] <- as.numeric(sub_data$Horizontal)
    ver_list[[sub]] <- as.numeric(sub_data$Vertical)
  }
  
  # Combine into matrices
  HorMat <- do.call(cbind, hor_list)
  VerMat <- do.call(cbind, ver_list)
  
  colnames(HorMat) <- subjects
  colnames(VerMat) <- subjects
  
  # Pairwise correlations
  resHor <- cor(HorMat, use = "pairwise.complete.obs")
  resVer <- cor(VerMat, use = "pairwise.complete.obs")
  
  diag(resHor) <- NA
  diag(resVer) <- NA
  
  aveHorR <- rowMeans(resHor, na.rm = TRUE)
  aveVerR <- rowMeans(resVer, na.rm = TRUE)
  
  return(list(
    aveHorR = aveHorR,
    aveVerR = aveVerR,
    subjects = subjects
  ))
}

# -------------------------------
# 5. Run ISC
# -------------------------------

ISC_result <- get_ISC_single_video(data, min_bins)

# -------------------------------
# 6. Compute Final ISC
# -------------------------------

meanISCHV <- rowMeans(
  cbind(ISC_result$aveHorR,
        ISC_result$aveVerR),
  na.rm = TRUE
)

ISC_table <- data.frame(
  subject = ISC_result$subjects,
  ISC_Horizontal = ISC_result$aveHorR,
  ISC_Vertical = ISC_result$aveVerR,
  ISC_Mean = meanISCHV
)

print(ISC_table)

# -------------------------------
# 7. Group Mean ISC
# -------------------------------

cat("\nGroup Mean ISC (Hor+Ver):",
    mean(meanISCHV, na.rm = TRUE), "\n")

