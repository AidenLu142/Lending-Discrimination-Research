import gc
import time

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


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


rejected_data = pd.read_csv(
    "original_reward_zero_rows.csv"
)

rejected_data = rejected_data.drop(
    columns=["X", "Unnamed: 0", "reward"],
    errors="ignore"
)


predictor_columns = [
    column
    for column in approved_data.columns
    if column != "reward"
]

categorical_columns = [
    column
    for column in ["gender"]
    if column in predictor_columns
]

numeric_columns = [
    column
    for column in predictor_columns
    if column not in categorical_columns
]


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

approved_observed_repaid = approved_data[
    "reward"
].to_numpy()

rejected_predictors = rejected_data[
    predictor_columns
].copy()


def create_preprocessor() -> ColumnTransformer:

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


def create_random_forest() -> RandomForestClassifier:

    return RandomForestClassifier(
        n_estimators=5000,
        max_features=2,
        criterion="gini",
        bootstrap=True,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        random_state=123,
        n_jobs=-1,
        verbose=1
    )


def predict_repaid_vote_probability(
    model: RandomForestClassifier,
    predictors: np.ndarray
) -> np.ndarray:

    repaid_votes = np.zeros(
        predictors.shape[0]
    )

    for tree in model.estimators_:
        repaid_votes += tree.predict(
            predictors
        )

    return repaid_votes / len(
        model.estimators_
    )


def calculate_log_loss(
    observed_repaid: np.ndarray,
    probability_repaid: np.ndarray
) -> float:

    probability_repaid = np.clip(
        probability_repaid,
        1e-15,
        1 - 1e-15
    )

    return -np.mean(
        observed_repaid
        * np.log(probability_repaid)
        +
        (1 - observed_repaid)
        * np.log(1 - probability_repaid)
    )


folds = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=123
)

approved_oof_prob_repaid = np.zeros(
    len(approved_data)
)

approved_oof_fold = np.zeros(
    len(approved_data),
    dtype=int
)

overall_start_time = time.perf_counter()


for fold_number, (
    fold_training_index,
    fold_holdout_index
) in enumerate(
    folds.split(
        approved_predictors,
        approved_observed_repaid
    ),
    start=1
):

    fold_start_time = time.perf_counter()

    print(
        f"\nStarting OOF fold {fold_number}/5",
        flush=True
    )

    fold_preprocessor = create_preprocessor()

    fold_training_predictors = (
        fold_preprocessor.fit_transform(
            approved_predictors.iloc[
                fold_training_index
            ]
        )
    )

    fold_holdout_predictors = (
        fold_preprocessor.transform(
            approved_predictors.iloc[
                fold_holdout_index
            ]
        )
    )

    fold_model = create_random_forest()

    fold_model.fit(
        fold_training_predictors,
        approved_observed_repaid[
            fold_training_index
        ]
    )

    approved_oof_prob_repaid[
        fold_holdout_index
    ] = predict_repaid_vote_probability(
        fold_model,
        fold_holdout_predictors
    )

    approved_oof_fold[
        fold_holdout_index
    ] = fold_number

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

    print(
        f"Completed fold {fold_number}/5\n"
        f"OOF progress: {20 * fold_number:.1f}%\n"
        f"Time for this fold: "
        f"{fold_elapsed_time / 60:.2f} minutes\n"
        f"Total elapsed time: "
        f"{total_elapsed_time / 60:.2f} minutes\n"
        f"Estimated OOF time remaining: "
        f"{estimated_remaining_time / 60:.2f} minutes",
        flush=True
    )

    del fold_model
    del fold_preprocessor
    del fold_training_predictors
    del fold_holdout_predictors

    gc.collect()


approved_oof_prob_default = (
    1 - approved_oof_prob_repaid
)

approved_oof_log_loss = calculate_log_loss(
    approved_observed_repaid,
    approved_oof_prob_repaid
)


approved_predictions = approved_data.copy()

approved_predictions[
    "rf_oof_fold"
] = approved_oof_fold

approved_predictions[
    "rf_oof_prob_repaid"
] = approved_oof_prob_repaid

approved_predictions[
    "rf_oof_prob_default"
] = approved_oof_prob_default

approved_predictions.to_csv(
    "rf_approved_out_of_fold_probabilities.csv",
    index=False
)


print(
    f"\nFive-fold OOF log loss: "
    f"{approved_oof_log_loss:.6f}"
)

print(
    "\nFitting one final 5,000-tree forest "
    "on all approved applicants...",
    flush=True
)

final_model_start_time = time.perf_counter()

final_preprocessor = create_preprocessor()

all_approved_predictors = (
    final_preprocessor.fit_transform(
        approved_predictors
    )
)

all_rejected_predictors = (
    final_preprocessor.transform(
        rejected_predictors
    )
)

final_model = create_random_forest()

final_model.fit(
    all_approved_predictors,
    approved_observed_repaid
)

rejected_prob_repaid = (
    predict_repaid_vote_probability(
        final_model,
        all_rejected_predictors
    )
)

rejected_prob_default = (
    1 - rejected_prob_repaid
)

final_model_elapsed_time = (
    time.perf_counter()
    - final_model_start_time
)

print(
    f"Final model completed in "
    f"{final_model_elapsed_time / 60:.2f} minutes.",
    flush=True
)


rejected_predictions = rejected_data.copy()

rejected_predictions[
    "rf_prob_repaid"
] = rejected_prob_repaid

rejected_predictions[
    "rf_prob_default"
] = rejected_prob_default

rejected_predictions.to_csv(
    "rf_rejected_default_probabilities.csv",
    index=False
)


total_elapsed_time = (
    time.perf_counter()
    - overall_start_time
)

print(
    f"\nTotal runtime: "
    f"{total_elapsed_time / 60:.2f} minutes"
)

print(
    "\nSaved:\n"
    "rf_approved_out_of_fold_probabilities.csv\n"
    "rf_rejected_default_probabilities.csv"
)