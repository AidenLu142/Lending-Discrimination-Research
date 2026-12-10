import gc
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OrdinalEncoder,
    StandardScaler
)


# ============================================================
# SUPPRESS EXPECTED MAX-EPOCH WARNING
# ============================================================

warnings.filterwarnings(
    "ignore",
    category=ConvergenceWarning
)


# ============================================================
# LOAD APPROVED DATA
# ============================================================

approved_data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

approved_data = approved_data.drop(
    columns=["X", "Unnamed: 0"],
    errors="ignore"
)

approved_data["reward"] = pd.to_numeric(
    approved_data["reward"]
).astype(int)


# ============================================================
# LOAD REJECTED DATA
#
# reward in this file is only a placeholder,
# so it is NOT used as an observed outcome.
# ============================================================

rejected_data = pd.read_csv(
    "original_reward_zero_rows.csv"
)

rejected_data = rejected_data.drop(
    columns=[
        "X",
        "Unnamed: 0",
        "reward"
    ],
    errors="ignore"
)


# ============================================================
# DEFINE PREDICTORS
# ============================================================

predictor_columns = [
    column
    for column in approved_data.columns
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


# Check that rejected data contains all predictors
missing_rejected_columns = [
    column
    for column in predictor_columns
    if column not in rejected_data.columns
]

if missing_rejected_columns:
    raise ValueError(
        "Rejected data is missing these predictors: "
        + ", ".join(missing_rejected_columns)
    )


approved_predictors = approved_data[
    predictor_columns
].copy()

approved_outcome = approved_data[
    "reward"
].to_numpy()

rejected_predictors = rejected_data[
    predictor_columns
].copy()


# ============================================================
# CREATE PREPROCESSOR
#
# Numeric predictors:
#   median imputation
#   standardization
#
# Gender:
#   most-frequent imputation
#   ordinal encoding
# ============================================================

def create_preprocessor():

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

    return ColumnTransformer(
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


# ============================================================
# CREATE NEURAL NETWORK
#
# FIXED PARAMETERS FROM TUNING:
#
# hidden layers = (32, 16, 8)
# learning rate = 0.0005
# epochs = 49
#
# NO TUNING OCCURS HERE
# ============================================================

def create_neural_network():

    return MLPClassifier(

        hidden_layer_sizes=(
            32,
            16,
            8
        ),

        activation="relu",

        solver="adam",

        learning_rate_init=0.0005,

        batch_size=256,

        alpha=0.0001,

        max_iter=49,

        shuffle=True,

        # Prevent stopping before the
        # selected 49 epochs
        early_stopping=False,

        tol=0.0,

        n_iter_no_change=50,

        random_state=123
    )


# ============================================================
# FIVE-FOLD OOF SETUP
# ============================================================

folds = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=123
)


approved_oof_prob_repaid = np.zeros(
    len(approved_data)
)

approved_oof_prob_default = np.zeros(
    len(approved_data)
)

approved_oof_fold = np.zeros(
    len(approved_data),
    dtype=int
)


overall_start_time = time.perf_counter()


# ============================================================
# FIVE-FOLD OUT-OF-FOLD PREDICTION
# ============================================================

for fold_number, (
    fold_training_index,
    fold_holdout_index
) in enumerate(
    folds.split(
        approved_predictors,
        approved_outcome
    ),
    start=1
):

    fold_start_time = time.perf_counter()

    print(
        f"\nStarting OOF fold "
        f"{fold_number}/5",
        flush=True
    )


    # --------------------------------------------------------
    # NEW preprocessing model for this fold
    # --------------------------------------------------------

    fold_preprocessor = create_preprocessor()


    # --------------------------------------------------------
    # Fit imputation and scaling ONLY
    # on this fold's training observations
    # --------------------------------------------------------

    fold_training_x = (
        fold_preprocessor.fit_transform(
            approved_predictors.iloc[
                fold_training_index
            ]
        )
    )


    # --------------------------------------------------------
    # Apply those same transformations
    # to the held-out 20%
    # --------------------------------------------------------

    fold_holdout_x = (
        fold_preprocessor.transform(
            approved_predictors.iloc[
                fold_holdout_index
            ]
        )
    )


    # --------------------------------------------------------
    # Fit selected neural network
    # --------------------------------------------------------

    fold_model = create_neural_network()

    fold_model.fit(
        fold_training_x,
        approved_outcome[
            fold_training_index
        ]
    )


    # --------------------------------------------------------
    # Probability of reward = 1 = repaid
    # --------------------------------------------------------

    fold_prob_repaid = (
        fold_model.predict_proba(
            fold_holdout_x
        )[:, 1]
    )


    # --------------------------------------------------------
    # Probability of default
    #
    # reward = 0 means default
    # --------------------------------------------------------

    fold_prob_default = (
        1 - fold_prob_repaid
    )


    # --------------------------------------------------------
    # Put predictions back into original rows
    # --------------------------------------------------------

    approved_oof_prob_repaid[
        fold_holdout_index
    ] = fold_prob_repaid

    approved_oof_prob_default[
        fold_holdout_index
    ] = fold_prob_default

    approved_oof_fold[
        fold_holdout_index
    ] = fold_number


    # --------------------------------------------------------
    # TIMING
    # --------------------------------------------------------

    fold_elapsed_time = (
        time.perf_counter()
        - fold_start_time
    )

    total_elapsed_time = (
        time.perf_counter()
        - overall_start_time
    )

    average_fold_time = (
        total_elapsed_time
        / fold_number
    )

    folds_remaining = (
        5 - fold_number
    )

    estimated_remaining_time = (
        average_fold_time
        * folds_remaining
    )

    percent_complete = (
        100
        * fold_number
        / 5
    )


    print(
        f"Completed fold "
        f"{fold_number}/5\n"
        f"Progress: "
        f"{percent_complete:.1f}%\n"
        f"Epochs used: "
        f"{fold_model.n_iter_}\n"
        f"Time for this fold: "
        f"{fold_elapsed_time / 60:.2f} minutes\n"
        f"Total OOF elapsed time: "
        f"{total_elapsed_time / 60:.2f} minutes\n"
        f"Estimated OOF time remaining: "
        f"{estimated_remaining_time / 60:.2f} minutes",
        flush=True
    )


    # --------------------------------------------------------
    # FREE MEMORY
    # --------------------------------------------------------

    del fold_model
    del fold_preprocessor
    del fold_training_x
    del fold_holdout_x

    gc.collect()


# ============================================================
# OOF LOG LOSS
# ============================================================

approved_oof_log_loss = log_loss(
    approved_outcome,
    approved_oof_prob_repaid,
    labels=[0, 1]
)


print(
    f"\nFive-fold OOF log loss: "
    f"{approved_oof_log_loss:.6f}"
)


# ============================================================
# SAVE APPROVED OOF PROBABILITIES
# ============================================================

approved_predictions = (
    approved_data.copy()
)

approved_predictions[
    "nn_oof_fold"
] = approved_oof_fold

approved_predictions[
    "nn_oof_prob_repaid"
] = approved_oof_prob_repaid

approved_predictions[
    "nn_oof_prob_default"
] = approved_oof_prob_default


approved_predictions.to_csv(
    "neural_network_approved_out_of_fold_probabilities.csv",
    index=False
)


print(
    "\nSaved approved OOF probabilities.",
    flush=True
)


# ============================================================
# FINAL MODEL FOR REJECTED APPLICANTS
#
# Train ONE neural network on ALL approved applicants.
#
# Same architecture
# Same learning rate
# Same 49 epochs
# ============================================================

print(
    "\nFitting final neural network on "
    "all approved applicants...",
    flush=True
)

final_start_time = time.perf_counter()


# ============================================================
# FIT PREPROCESSING ON ALL APPROVED APPLICANTS
# ============================================================

final_preprocessor = (
    create_preprocessor()
)

all_approved_x = (
    final_preprocessor.fit_transform(
        approved_predictors
    )
)

all_rejected_x = (
    final_preprocessor.transform(
        rejected_predictors
    )
)


# ============================================================
# FIT FINAL SELECTED MODEL
# ============================================================

final_model = (
    create_neural_network()
)

final_model.fit(
    all_approved_x,
    approved_outcome
)


# ============================================================
# PREDICT REJECTED APPLICANTS
# ============================================================

rejected_prob_repaid = (
    final_model.predict_proba(
        all_rejected_x
    )[:, 1]
)

rejected_prob_default = (
    1 - rejected_prob_repaid
)


# ============================================================
# SAVE REJECTED PREDICTIONS
# ============================================================

rejected_predictions = (
    rejected_data.copy()
)

rejected_predictions[
    "nn_prob_repaid"
] = rejected_prob_repaid

rejected_predictions[
    "nn_prob_default"
] = rejected_prob_default


rejected_predictions.to_csv(
    "neural_network_rejected_default_probabilities.csv",
    index=False
)


# ============================================================
# FINAL TIMING
# ============================================================

final_elapsed_time = (
    time.perf_counter()
    - final_start_time
)

total_elapsed_time = (
    time.perf_counter()
    - overall_start_time
)


print(
    f"\nFinal model epochs: "
    f"{final_model.n_iter_}"
)

print(
    f"Final all-approved model completed in "
    f"{final_elapsed_time / 60:.2f} minutes."
)

print(
    f"Total runtime: "
    f"{total_elapsed_time / 60:.2f} minutes."
)


print(
    "\nSaved:\n"
    "neural_network_approved_out_of_fold_probabilities.csv\n"
    "neural_network_rejected_default_probabilities.csv"
)