library(caret)
library(dplyr)
library(mgcv)

options(scipen = 999)

s_data <- read.csv(
  "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
) %>%
  select(-X)

s_data$reward <- as.integer(s_data$reward)
s_data$gender <- factor(s_data$gender)

s_gam_formula <- reward ~
  s(age, k = 80) +
  s(salary, k = 80) +
  s(loan_amount, k = 80) +
  s(credit_score, k = 80) +
  s(connections, k = 160) +
  s(contacts, k = 80) +
  s(messages, k = 80) +
  s(apps, k = 80) +
  gender

calculate_log_loss <- function(observed, probability) {
  probability <- pmin(
    pmax(probability, 1e-15),
    1 - 1e-15
  )
  
  -mean(
    observed * log(probability) +
      (1 - observed) * log(1 - probability)
  )
}

set.seed(123)

s_train_index <- createDataPartition(
  factor(s_data$reward),
  p = 0.60,
  list = FALSE
)

s_training_data <- s_data[s_train_index, ]
s_remaining_data <- s_data[-s_train_index, ]

s_validation_index <- createDataPartition(
  factor(s_remaining_data$reward),
  p = 0.50,
  list = FALSE
)

s_validation_data <- s_remaining_data[s_validation_index, ]
s_test_data <- s_remaining_data[-s_validation_index, ]

s_validation_fit <- bam(
  s_gam_formula,
  data = s_training_data,
  family = binomial,
  method = "fREML",
  discrete = TRUE
)

s_validation_prob_repaid <- predict(
  s_validation_fit,
  newdata = s_validation_data,
  type = "response"
)

s_validation_log_loss <- calculate_log_loss(
  s_validation_data$reward,
  s_validation_prob_repaid
)

s_training_validation_data <- rbind(
  s_training_data,
  s_validation_data
)

s_test_fit <- bam(
  s_gam_formula,
  data = s_training_validation_data,
  family = binomial,
  method = "fREML",
  discrete = TRUE
)

s_test_prob_repaid <- predict(
  s_test_fit,
  newdata = s_test_data,
  type = "response"
)

s_test_log_loss <- calculate_log_loss(
  s_test_data$reward,
  s_test_prob_repaid
)

set.seed(123)

s_folds <- createFolds(
  factor(s_data$reward),
  k = 5,
  list = TRUE,
  returnTrain = FALSE
)

s_oof_prob_repaid <- numeric(nrow(s_data))

for (i in seq_along(s_folds)) {
  s_holdout_index <- s_folds[[i]]
  
  s_fold_fit <- bam(
    s_gam_formula,
    data = s_data[-s_holdout_index, ],
    family = binomial,
    method = "fREML",
    discrete = TRUE
  )
  
  s_oof_prob_repaid[s_holdout_index] <- predict(
    s_fold_fit,
    newdata = s_data[s_holdout_index, ],
    type = "response"
  )
}

s_oof_prob_default <- 1 - s_oof_prob_repaid

s_oof_log_loss <- calculate_log_loss(
  s_data$reward,
  s_oof_prob_repaid
)

print(
  data.frame(
    measurement = c(
      "Validation log loss",
      "Test log loss",
      "Five-fold OOF log loss"
    ),
    log_loss = c(
      s_validation_log_loss,
      s_test_log_loss,
      s_oof_log_loss
      
    )
  )
)

s_approved_predictions <- s_data %>%
  mutate(
    gam_oof_prob_repaid = s_oof_prob_repaid,
    gam_oof_prob_default = s_oof_prob_default
  )

write.csv(
  s_approved_predictions,
  "gam_approved_out_of_fold_probabilities.csv",
  row.names = FALSE
)


s_final_fit <- bam(
  s_gam_formula,
  data = s_data,
  family = binomial,
  method = "fREML",
  discrete = TRUE
)

s_data_two <- read.csv(
  "original_reward_zero_rows.csv"
) %>%
  select(-X)

s_data_two$gender <- factor(
  s_data_two$gender,
  levels = levels(s_data$gender)
)

s_denied_prob_repaid <- predict(
  s_final_fit,
  newdata = s_data_two,
  type = "response"
)

s_denied_prob_default <- 1 - s_denied_prob_repaid

s_denied_predictions <- s_data_two %>%
  mutate(
    gam_prob_repaid = s_denied_prob_repaid,
    gam_prob_default = s_denied_prob_default
  )

write.csv(
  s_denied_predictions,
  "gam_denied_default_probabilities.csv",
  row.names = FALSE
)

