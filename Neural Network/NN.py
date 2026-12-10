import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OrdinalEncoder,
    StandardScaler
)


# ============================================================
# SUPPRESS CONVERGENCE WARNINGS DURING TUNING
# ============================================================

warnings.filterwarnings(
    "ignore",
    category=ConvergenceWarning
)


# ============================================================
# LOAD DATA
# ============================================================

nn_data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

nn_data = nn_data.drop(
    columns=["X", "Unnamed: 0"],
    errors="ignore"
)

nn_data["reward"] = pd.to_numeric(
    nn_data["reward"]
).astype(int)


# ============================================================
# 60 / 20 / 20 STRATIFIED SPLIT
# ============================================================

split_random_state = np.random.RandomState(123)

training_data, remaining_data = train_test_split(
    nn_data,
    test_size=0.40,
    stratify=nn_data["reward"],
    random_state=split_random_state
)

validation_data, test_data = train_test_split(
    remaining_data,
    test_size=0.50,
    stratify=remaining_data["reward"],
    random_state=split_random_state
)


print(
    "Training observations:",
    len(training_data)
)

print(
    "Validation observations:",
    len(validation_data)
)

print(
    "Test observations:",
    len(test_data)
)


# ============================================================
# DEFINE PREDICTORS
# ============================================================

predictor_columns = [
    column
    for column in nn_data.columns
    if column != "reward"
]

categorical_columns = [
    "gender"
]

numeric_columns = [
    column
    for column in predictor_columns
    if column not in categorical_columns
]


training_predictors = training_data[
    predictor_columns
].copy()

validation_predictors = validation_data[
    predictor_columns
].copy()

test_predictors = test_data[
    predictor_columns
].copy()


training_outcome = training_data[
    "reward"
].to_numpy()

validation_outcome = validation_data[
    "reward"
].to_numpy()

test_outcome = test_data[
    "reward"
].to_numpy()


# ============================================================
# PREPROCESSING
#
# Numerical variables:
#     median imputation
#     standardization
#
# Gender:
#     most frequent imputation
#     ordinal encoding
#
# Everything is fit ONLY using the training set.
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ],
    remainder="drop"
)


training_x = preprocessor.fit_transform(
    training_predictors
)

validation_x = preprocessor.transform(
    validation_predictors
)

test_x = preprocessor.transform(
    test_predictors
)


# ============================================================
# TUNING VALUES
#
# 3 architectures with 2 hidden layers
# 3 architectures with 3 hidden layers
#
# We also tune learning rate.
# ============================================================

hidden_layer_values = [
    # 2 hidden layers
    (16, 8),
    (32, 16),
    (64, 32),

    # 3 hidden layers
    (16, 8, 4),
    (32, 16, 8),
    (64, 32, 16)
]


learning_rate_values = [
    0.001,
    0.0005,
    0.0001
]


# ============================================================
# TOTAL MODELS
# ============================================================

number_of_models = (
    len(hidden_layer_values)
    * len(learning_rate_values)
)

print(
    "\nTotal parameter combinations:",
    number_of_models
)


# ============================================================
# STORAGE
# ============================================================

results = []

best_validation_log_loss = np.inf

best_model = None

best_parameters = None

model_number = 0


# ============================================================
# START TIMER
# ============================================================

overall_start_time = time.perf_counter()


# ============================================================
# TUNING LOOP
# ============================================================

for hidden_layers in hidden_layer_values:

    for learning_rate in learning_rate_values:

        model_number += 1

        model_start_time = time.perf_counter()

        print(
            "\n"
            + "=" * 60
        )

        print(
            f"Starting model "
            f"{model_number}/{number_of_models}"
        )

        print(
            f"Hidden layers = {hidden_layers}"
        )

        print(
            f"Number of hidden layers = "
            f"{len(hidden_layers)}"
        )

        print(
            f"Learning rate = "
            f"{learning_rate}"
        )

        print(
            "=" * 60,
            flush=True
        )


        # ====================================================
        # CREATE NEURAL NETWORK
        #
        # Fixed:
        # activation = ReLU
        # optimizer = Adam
        # batch size = 256
        #
        # Tuned:
        # hidden layer sizes
        # learning rate
        # ====================================================

        current_model = MLPClassifier(

            hidden_layer_sizes=hidden_layers,

            activation="relu",

            solver="adam",

            learning_rate_init=learning_rate,

            batch_size=256,

            alpha=0.0001,

            max_iter=300,

            shuffle=True,

            early_stopping=False,

            random_state=123
        )


        # ====================================================
        # TRAIN ONLY ON TRAINING DATA
        # ====================================================

        current_model.fit(
            training_x,
            training_outcome
        )


        # ====================================================
        # VALIDATION PROBABILITIES
        #
        # reward = 1 means repaid
        # so [:, 1] is P(repaid)
        # ====================================================

        validation_prob_repaid = (
            current_model.predict_proba(
                validation_x
            )[:, 1]
        )


        # ====================================================
        # VALIDATION LOG LOSS
        # ====================================================

        current_validation_log_loss = (
            log_loss(
                validation_outcome,
                validation_prob_repaid,
                labels=[0, 1]
            )
        )


        # ====================================================
        # NUMBER OF EPOCHS ACTUALLY USED
        # ====================================================

        epochs_used = (
            current_model.n_iter_
        )


        # ====================================================
        # SAVE RESULT
        # ====================================================

        results.append(
            {
                "number_of_hidden_layers":
                    len(hidden_layers),

                "hidden_layers":
                    str(hidden_layers),

                "learning_rate":
                    learning_rate,

                "epochs_used":
                    epochs_used,

                "validation_log_loss":
                    current_validation_log_loss
            }
        )


        # ====================================================
        # CHECK WHETHER THIS IS THE BEST MODEL
        # ====================================================

        if (
            current_validation_log_loss
            < best_validation_log_loss
        ):

            best_validation_log_loss = (
                current_validation_log_loss
            )

            best_model = current_model

            best_parameters = {

                "number_of_hidden_layers":
                    len(hidden_layers),

                "hidden_layers":
                    hidden_layers,

                "learning_rate":
                    learning_rate,

                "epochs_used":
                    epochs_used
            }


        # ====================================================
        # TIME CALCULATIONS
        # ====================================================

        model_elapsed_time = (
            time.perf_counter()
            - model_start_time
        )

        total_elapsed_time = (
            time.perf_counter()
            - overall_start_time
        )

        average_time_per_model = (
            total_elapsed_time
            / model_number
        )

        models_remaining = (
            number_of_models
            - model_number
        )

        estimated_remaining_time = (
            average_time_per_model
            * models_remaining
        )

        percent_complete = (
            100
            * model_number
            / number_of_models
        )


        # ====================================================
        # PRINT CURRENT RESULTS
        # ====================================================

        print(
            "\nModel finished."
        )

        print(
            f"Epochs used: "
            f"{epochs_used}"
        )

        print(
            f"Validation log loss: "
            f"{current_validation_log_loss:.6f}"
        )

        print(
            f"Current best validation log loss: "
            f"{best_validation_log_loss:.6f}"
        )

        print(
            f"Progress: "
            f"{model_number}/{number_of_models} "
            f"({percent_complete:.1f}%)"
        )

        print(
            f"Time for this model: "
            f"{model_elapsed_time / 60:.2f} minutes"
        )

        print(
            f"Total elapsed time: "
            f"{total_elapsed_time / 60:.2f} minutes"
        )

        print(
            f"Estimated time remaining: "
            f"{estimated_remaining_time / 60:.2f} minutes"
        )


# ============================================================
# TUNING RESULTS TABLE
# ============================================================

tuning_results = pd.DataFrame(
    results
)

tuning_results = (
    tuning_results
    .sort_values(
        "validation_log_loss"
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# TEST SET
#
# Test set has never been used during tuning.
#
# Evaluate ONLY the model with the lowest validation
# log loss.
#
# DO NOT refit the model.
# ============================================================

print(
    "\n"
    + "=" * 60
)

print(
    "TUNING FINISHED"
)

print(
    "=" * 60
)


test_prob_repaid = (
    best_model.predict_proba(
        test_x
    )[:, 1]
)


final_test_log_loss = log_loss(
    test_outcome,
    test_prob_repaid,
    labels=[0, 1]
)


# ============================================================
# TOTAL TIME
# ============================================================

total_runtime = (
    time.perf_counter()
    - overall_start_time
)


# ============================================================
# PRINT RESULTS
# ============================================================

print(
    "\nTuning results ranked from best to worst:"
)

print(
    tuning_results.to_string(
        index=False
    )
)


print(
    "\nBest parameters:"
)

print(
    best_parameters
)


print(
    "\nBest validation log loss:"
)

print(
    f"{best_validation_log_loss:.6f}"
)


print(
    "\nFinal test log loss:"
)

print(
    f"{final_test_log_loss:.6f}"
)


print(
    "\nTotal tuning time:"
)

print(
    f"{total_runtime / 60:.2f} minutes"
)