library(caret)
library(dplyr)
library(mgcv)

set.seed(123)

s_data <- read.csv(
  "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
) %>%
  select(-X)

s_data$reward <- as.integer(s_data$reward)
s_data$gender <- factor(s_data$gender)

train_index <- createDataPartition(
  factor(s_data$reward),
  p = 0.60,
  list = FALSE
)

training_data <- s_data[train_index, ]
remaining_data <- s_data[-train_index, ]

validation_index <- createDataPartition(
  factor(remaining_data$reward),
  p = 0.50,
  list = FALSE
)

validation_data <- remaining_data[validation_index, ]
test_data <- remaining_data[-validation_index, ]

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

create_gam_formula <- function(basis_dimension) {
  as.formula(
    paste0(
      "reward ~ ",
      "s(age, k = ", basis_dimension, ") + ",
      "s(salary, k = ", basis_dimension, ") + ",
      "s(loan_amount, k = ", basis_dimension, ") + ",
      "s(credit_score, k = ", basis_dimension, ") + ",
      "s(connections, k = ", basis_dimension, ") + ",
      "s(contacts, k = ", basis_dimension, ") + ",
      "s(messages, k = ", basis_dimension, ") + ",
      "s(apps, k = ", basis_dimension, ") + ",
      "gender"
    )
  )
}

basis_dimension_values <- c(
  40, 80, 100,120, 160
)

validation_log_losses <- numeric(
  length(basis_dimension_values)
)

best_validation_log_loss <- Inf
best_basis_dimension <- NA
best_gam_fit <- NULL

for (i in seq_along(basis_dimension_values)) {
  
  current_basis_dimension <- basis_dimension_values[i]
  
  current_gam_fit <- bam(
    create_gam_formula(
      current_basis_dimension
    ),
    data = training_data,
    family = binomial,
    method = "fREML",
    discrete = TRUE
  )
  
  validation_prob_1 <- predict(
    current_gam_fit,
    newdata = validation_data,
    type = "response"
  )
  
  validation_log_losses[i] <- calculate_log_loss(
    validation_data$reward,
    validation_prob_1
  )
  
  if (
    validation_log_losses[i] <
    best_validation_log_loss
  ) {
    best_validation_log_loss <- validation_log_losses[i]
    best_basis_dimension <- current_basis_dimension
    best_gam_fit <- current_gam_fit
  }
}

test_prob_1 <- predict(
  best_gam_fit,
  newdata = test_data,
  type = "response"
)

final_test_log_loss <- calculate_log_loss(
  test_data$reward,
  test_prob_1
)

tuning_results <- data.frame(
  basis_dimension = basis_dimension_values,
  validation_log_loss = validation_log_losses
)

plot(
  tuning_results$basis_dimension,
  tuning_results$validation_log_loss,
  type = "b",
  pch = 16,
  xlab = "Basis dimension",
  ylab = "Validation log loss",
  main = "GAM validation loss"
)

print(
  data.frame(
    basis_dimension = basis_dimension_values,
    validation_log_loss = validation_log_losses
  )
)

print(
  list(
    best_basis_dimension = best_basis_dimension,
    best_validation_log_loss =
      best_validation_log_loss,
    final_test_log_loss =
      final_test_log_loss
  )
)