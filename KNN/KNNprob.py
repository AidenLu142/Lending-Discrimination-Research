import time

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

RANDOM_STATE = 123
BEST_K = 650
NUMBER_OF_FOLDS = 5

INPUT_FILE = (
    "fintech_fair_decision_making_"
    "no_original_zero_rewards_cleaned.csv"
)

OUTPUT_FILE = (
    "knn_approved_out_of_fold_probabilities.csv"
)


# --------------------------------------------------
# 2. Load approved-applicant data
# --------------------------------------------------

knn_data = pd.read_csv(INPUT_FILE)

# Remove the CSV index column, when present
if "X" in knn_data.columns:
    knn_data = knn_data.drop(columns="X")

# Convert reward into named categories
knn_data["reward"] = knn_data["reward"].map(
    {
        0: "Default",
        1: "Repaid",
    }
)

# Reset row positions so array indices match DataFrame positions
knn_data = knn_data.reset_index(drop=True)

# Confirm that reward was converted correctly
if knn_data["reward"].isna().any():
    raise ValueError(
        "Some reward values were not 0 or 1."
    )

print("Approved outcome counts:")
print(knn_data["reward"].value_counts())

print(
    "\nTotal approved applicants:",
    len(knn_data),
)


# --------------------------------------------------
# 3. Separate predictors and outcome
# --------------------------------------------------

x_approved = knn_data.drop(columns="reward")
y_approved = knn_data["reward"]

# KNN cannot handle missing predictor values
if x_approved.isna().any().any():
    missing_columns = x_approved.columns[
        x_approved.isna().any()
    ].tolist()

    raise ValueError(
        "Missing predictor values found in: "
        + ", ".join(missing_columns)
    )


# --------------------------------------------------
# 4. Identify numeric and categorical predictors
# --------------------------------------------------

numeric_predictors = x_approved.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_predictors = [
    column
    for column in x_approved.columns
    if column not in numeric_predictors
]

print(
    "\nNumeric predictors:",
    numeric_predictors,
)

print(
    "Categorical predictors:",
    categorical_predictors,
)


# --------------------------------------------------
# 5. Create storage for out-of-fold predictions
# --------------------------------------------------

approved_default_probability = np.full(
    len(knn_data),
    np.nan,
    dtype=float,
)

prediction_fold = np.zeros(
    len(knn_data),
    dtype=int,
)


# --------------------------------------------------
# 6. Create five stratified folds
# --------------------------------------------------

fold_generator = StratifiedKFold(
    n_splits=NUMBER_OF_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# --------------------------------------------------
# 7. Generate out-of-fold probabilities
# --------------------------------------------------

overall_start_time = time.time()

for fold_number, (
    fold_train_index,
    fold_prediction_index,
) in enumerate(
    fold_generator.split(
        x_approved,
        y_approved,
    ),
    start=1,
):

    fold_start_time = time.time()

    print(
        f"\nStarting fold {fold_number} "
        f"of {NUMBER_OF_FOLDS}"
    )

    print(
        "Fold training observations:",
        len(fold_train_index),
    )

    print(
        "Fold prediction observations:",
        len(fold_prediction_index),
    )

    # Data used to train this fold's model
    x_fold_train = x_approved.iloc[
        fold_train_index
    ]

    y_fold_train = y_approved.iloc[
        fold_train_index
    ]

    # Applicants excluded from this fold's training data
    x_fold_prediction = x_approved.iloc[
        fold_prediction_index
    ]

    # Define preprocessing separately within each fold
    transformers = []

    if numeric_predictors:
        transformers.append(
            (
                "numeric",
                "passthrough",
                numeric_predictors,
            )
        )

    if categorical_predictors:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_predictors,
            )
        )

    fold_preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    # Build the KNN pipeline
    fold_model = Pipeline(
        steps=[
            (
                "preprocessor",
                fold_preprocessor,
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=BEST_K,
                    weights="uniform",
                    metric="minkowski",
                    p=2,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print("Fitting fold model...")

    fold_model.fit(
        x_fold_train,
        y_fold_train,
    )

    print("Calculating held-out probabilities...")

    fold_probabilities = fold_model.predict_proba(
        x_fold_prediction
    )

    class_names = fold_model.named_steps[
        "knn"
    ].classes_

    default_column = np.where(
        class_names == "Default"
    )[0][0]

    # Store probabilities in their original row positions
    approved_default_probability[
        fold_prediction_index
    ] = fold_probabilities[
        :,
        default_column,
    ]

    prediction_fold[
        fold_prediction_index
    ] = fold_number

    fold_minutes = (
        time.time() - fold_start_time
    ) / 60

    elapsed_minutes = (
        time.time() - overall_start_time
    ) / 60

    print(
        f"Finished fold {fold_number} "
        f"in {fold_minutes:.2f} minutes."
    )

    print(
        f"Total elapsed time: "
        f"{elapsed_minutes:.2f} minutes."
    )


# --------------------------------------------------
# 8. Verify that everyone received a probability
# --------------------------------------------------

missing_probability_count = np.isnan(
    approved_default_probability
).sum()

print(
    "\nMissing probabilities:",
    missing_probability_count,
)

if missing_probability_count != 0:
    raise RuntimeError(
        "Some applicants did not receive "
        "an out-of-fold probability."
    )

if np.any(prediction_fold == 0):
    raise RuntimeError(
        "Some applicants were not assigned "
        "to a prediction fold."
    )


# --------------------------------------------------
# 9. Create approved-applicant results
# --------------------------------------------------

knn_approved_results = knn_data.copy()

# Row number from the cleaned CSV
knn_approved_results.insert(
    0,
    "approved_row_id",
    np.arange(
        1,
        len(knn_approved_results) + 1,
    ),
)

knn_approved_results[
    "prediction_fold"
] = prediction_fold

knn_approved_results[
    "knn_default_probability"
] = approved_default_probability


# --------------------------------------------------
# 10. Display probability summaries
# --------------------------------------------------

print(
    "\nOverall predicted default-probability summary:"
)

print(
    knn_approved_results[
        "knn_default_probability"
    ].describe(
        percentiles=[
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99,
        ]
    )
)

print(
    "\nProbabilities by actual outcome:"
)

print(
    knn_approved_results.groupby(
        "reward",
        observed=False,
    )["knn_default_probability"].agg(
        [
            "count",
            "mean",
            "median",
            "min",
            "max",
        ]
    )
)


# --------------------------------------------------
# 11. Save results
# --------------------------------------------------

knn_approved_results.to_csv(
    OUTPUT_FILE,
    index=False,
)

total_minutes = (
    time.time() - overall_start_time
) / 60

print(
    f"\nSaved results to: {OUTPUT_FILE}"
)

print(
    f"Total running time: "
    f"{total_minutes:.2f} minutes."
)