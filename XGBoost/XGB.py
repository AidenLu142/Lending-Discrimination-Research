import gc
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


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
# reward in this dataset is not an observed outcome,
# so remove it.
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


# Make sure rejected data has all predictors
missing_rejected_columns = [
    column
    for column in predictor_columns
    if column not in rejected_data.columns
]

if missing_rejected_columns:

    raise ValueError(
        "Rejected data is missing these predictors: "
        + ", ".join(
            missing_rejected_columns
        )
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
# Numeric variables:
# median imputation
#
# Gender:
# most frequent imputation + encoding
# ============================================================

def create_preprocessor():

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

    return preprocessor


# ============================================================
# CREATE XGBOOST MODEL
#
# These are your already-selected parameters.
# NO TUNING occurs here.
# ============================================================

def create_xgboost_model():

    model = xgb.XGBClassifier(

        objective="binary:logistic",

        eval_metric="logloss",

        n_estimators=774,

        max_depth=7,

        learning_rate=0.03,

        min_child_weight=5,

        subsample=1.0,

        colsample_bytree=1.0,

        reg_alpha=0.0,

        reg_lambda=1.0,

        scale_pos_weight=1.0,

        tree_method="hist",

        random_state=123,

        n_jobs=-1
    )

    return model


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
# FIVE-FOLD OOF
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
    # Create new imputer/encoder for THIS fold
    # --------------------------------------------------------

    fold_preprocessor = (
        create_preprocessor()
    )


    # --------------------------------------------------------
    # Fit imputation ONLY using the fold training data
    # --------------------------------------------------------

    fold_training_x = (
        fold_preprocessor.fit_transform(
            approved_predictors.iloc[
                fold_training_index
            ]
        )
    )


    # --------------------------------------------------------
    # Apply training-fold imputation to holdout fold
    # --------------------------------------------------------

    fold_holdout_x = (
        fold_preprocessor.transform(
            approved_predictors.iloc[
                fold_holdout_index
            ]
        )
    )


    # --------------------------------------------------------
    # Fit XGBoost using fixed selected parameters
    # --------------------------------------------------------

    fold_model = (
        create_xgboost_model()
    )

    fold_model.fit(
        fold_training_x,
        approved_outcome[
            fold_training_index
        ],
        verbose=False
    )


    # --------------------------------------------------------
    # Predict holdout observations
    #
    # predict_proba[:, 1] =
    # P(reward = 1) =
    # P(repaid)
    # --------------------------------------------------------

    fold_prob_repaid = (
        fold_model.predict_proba(
            fold_holdout_x
        )[:, 1]
    )

    fold_prob_default = (
        1 - fold_prob_repaid
    )


    # --------------------------------------------------------
    # Save OOF probabilities in their original rows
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
    # Timing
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

    estimated_remaining_time = (
        average_fold_time
        * (5 - fold_number)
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
        f"Time for this fold: "
        f"{fold_elapsed_time / 60:.2f} minutes\n"
        f"Total elapsed time: "
        f"{total_elapsed_time / 60:.2f} minutes\n"
        f"Estimated OOF time remaining: "
        f"{estimated_remaining_time / 60:.2f} minutes",
        flush=True
    )


    # Free memory before next fold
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
# SAVE APPROVED OOF RESULTS
# ============================================================

approved_predictions = (
    approved_data.copy()
)

approved_predictions[
    "xg_oof_fold"
] = approved_oof_fold

approved_predictions[
    "xg_oof_prob_repaid"
] = approved_oof_prob_repaid

approved_predictions[
    "xg_oof_prob_default"
] = approved_oof_prob_default


approved_predictions.to_csv(
    "xgboost_approved_out_of_fold_probabilities.csv",
    index=False
)


print(
    "\nSaved approved OOF probabilities.",
    flush=True
)


# ============================================================
# FINAL MODEL FOR REJECTED APPLICANTS
#
# Fit the SAME fixed model on ALL approved applicants.
# ============================================================

print(
    "\nFitting final XGBoost model on "
    "all approved applicants...",
    flush=True
)

final_start_time = time.perf_counter()


# ------------------------------------------------------------
# Fit imputation using ALL approved applicants
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Same selected XGBoost model
#
# max_depth = 7
# learning_rate = 0.03
# min_child_weight = 5
# trees = 774
# ------------------------------------------------------------

final_model = (
    create_xgboost_model()
)

final_model.fit(
    all_approved_x,
    approved_outcome,
    verbose=False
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
# SAVE REJECTED RESULTS
# ============================================================

rejected_predictions = (
    rejected_data.copy()
)

rejected_predictions[
    "xg_prob_repaid"
] = rejected_prob_repaid

rejected_predictions[
    "xg_prob_default"
] = rejected_prob_default


rejected_predictions.to_csv(
    "xgboost_rejected_default_probabilities.csv",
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
    f"\nFinal all-approved model completed in "
    f"{final_elapsed_time / 60:.2f} minutes."
)

print(
    f"Total runtime: "
    f"{total_elapsed_time / 60:.2f} minutes."
)


print(
    "\nSaved:\n"
    "xgboost_approved_out_of_fold_probabilities.csv\n"
    "xgboost_rejected_default_probabilities.csv"
)