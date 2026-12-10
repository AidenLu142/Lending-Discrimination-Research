import time

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


# ============================================================
# LOAD DATA
# ============================================================

xg_data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

xg_data = xg_data.drop(
    columns=["X", "Unnamed: 0"],
    errors="ignore"
)

xg_data["reward"] = pd.to_numeric(
    xg_data["reward"]
).astype(int)


# ============================================================
# 60 / 20 / 20 STRATIFIED SPLIT
# ============================================================

split_random_state = np.random.RandomState(123)

training_data, remaining_data = train_test_split(
    xg_data,
    test_size=0.40,
    stratify=xg_data["reward"],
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
    for column in xg_data.columns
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
# IMPUTATION / PREPROCESSING
#
# Fit preprocessing ONLY on training data.
# This prevents validation/test leakage.
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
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
# Only three parameters are being tuned.
# ============================================================

max_depth_values = [
    3,
    5,
    7
]

learning_rate_values = [
    0.03,
    0.05,
    0.10
]

min_child_weight_values = [
    1,
    5
]


# ============================================================
# TOTAL NUMBER OF MODELS
# ============================================================

number_of_models = (
    len(max_depth_values)
    * len(learning_rate_values)
    * len(min_child_weight_values)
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

best_number_of_trees = None

model_number = 0


# ============================================================
# START TIMER
# ============================================================

overall_start_time = time.perf_counter()


# ============================================================
# TUNING LOOP
# ============================================================

for max_depth in max_depth_values:

    for learning_rate in learning_rate_values:

        for min_child_weight in min_child_weight_values:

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
                f"max_depth = {max_depth}"
            )

            print(
                f"learning_rate = "
                f"{learning_rate}"
            )

            print(
                f"min_child_weight = "
                f"{min_child_weight}"
            )

            print(
                "=" * 60,
                flush=True
            )


            # ------------------------------------------------
            # CREATE XGBOOST MODEL
            # ------------------------------------------------

            current_model = xgb.XGBClassifier(

                objective="binary:logistic",

                eval_metric="logloss",

                # Maximum number of trees
                n_estimators=5000,

                # Tuned parameters
                max_depth=max_depth,

                learning_rate=learning_rate,

                min_child_weight=min_child_weight,

                # Leave these fixed for now
                subsample=1.0,

                colsample_bytree=1.0,

                reg_alpha=0.0,

                reg_lambda=1.0,

                # No class weighting for now
                scale_pos_weight=1.0,

                # Fast algorithm for large datasets
                tree_method="hist",

                # Stop if validation loss does not
                # improve for 100 consecutive trees
                early_stopping_rounds=100,

                random_state=123,

                n_jobs=-1
            )


            # ------------------------------------------------
            # TRAIN ONLY ON TRAINING DATA
            #
            # Validation data is used ONLY to determine
            # early stopping and tuning performance.
            # ------------------------------------------------

            current_model.fit(

                training_x,

                training_outcome,

                eval_set=[
                    (
                        validation_x,
                        validation_outcome
                    )
                ],

                verbose=False
            )


            # ------------------------------------------------
            # VALIDATION PREDICTIONS
            # ------------------------------------------------

            validation_probability = (
                current_model.predict_proba(
                    validation_x
                )[:, 1]
            )


            # ------------------------------------------------
            # VALIDATION LOG LOSS
            # ------------------------------------------------

            current_validation_log_loss = (
                log_loss(
                    validation_outcome,
                    validation_probability,
                    labels=[0, 1]
                )
            )


            # ------------------------------------------------
            # NUMBER OF TREES SELECTED BY EARLY STOPPING
            #
            # best_iteration begins at 0, so add 1.
            # ------------------------------------------------

            current_number_of_trees = (
                current_model.best_iteration
                + 1
            )


            # ------------------------------------------------
            # SAVE RESULT
            # ------------------------------------------------

            results.append(
                {
                    "max_depth":
                        max_depth,

                    "learning_rate":
                        learning_rate,

                    "min_child_weight":
                        min_child_weight,

                    "number_of_trees":
                        current_number_of_trees,

                    "validation_log_loss":
                        current_validation_log_loss
                }
            )


            # ------------------------------------------------
            # CHECK WHETHER THIS IS THE BEST MODEL
            # ------------------------------------------------

            if (
                current_validation_log_loss
                < best_validation_log_loss
            ):

                best_validation_log_loss = (
                    current_validation_log_loss
                )

                best_model = current_model

                best_parameters = {

                    "max_depth":
                        max_depth,

                    "learning_rate":
                        learning_rate,

                    "min_child_weight":
                        min_child_weight
                }

                best_number_of_trees = (
                    current_number_of_trees
                )


            # =================================================
            # TIME CALCULATIONS
            # =================================================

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


            # ------------------------------------------------
            # PRINT CURRENT RESULTS + TIME
            # ------------------------------------------------

            print(
                "\nModel finished."
            )

            print(
                f"Trees used: "
                f"{current_number_of_trees}"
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

            print(
                f"Estimated total runtime: "
                f"{(
                    total_elapsed_time
                    + estimated_remaining_time
                ) / 60:.2f} minutes"
            )


# ============================================================
# CREATE TUNING RESULTS TABLE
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
# The test set has not been used at all above.
#
# We now evaluate ONLY the model that had the lowest
# validation log loss.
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


test_probability = (
    best_model.predict_proba(
        test_x
    )[:, 1]
)


final_test_log_loss = log_loss(
    test_outcome,
    test_probability,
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
# PRINT ALL RESULTS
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
    "\nBest number of trees:"
)

print(
    best_number_of_trees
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