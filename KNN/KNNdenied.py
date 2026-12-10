import os
import time

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier


# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

BEST_K = 650

APPROVED_INPUT_FILE = (
    "fintech_fair_decision_making_"
    "no_original_zero_rewards_cleaned.csv"
)

DENIED_INPUT_FILE = "original_reward_zero_rows.csv"

OUTPUT_FILE = "knn_denied_default_probabilities.csv"


# --------------------------------------------------
# 2. Helper for removing old CSV index columns
# --------------------------------------------------

def remove_index_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Remove index columns accidentally saved to CSV."""

    columns_to_remove = [
        column
        for column in data.columns
        if column == "X"
        or column.startswith("Unnamed:")
    ]

    if columns_to_remove:
        data = data.drop(columns=columns_to_remove)

    return data


# --------------------------------------------------
# 3. Load approved borrowers
# --------------------------------------------------

approved_data = pd.read_csv(
    APPROVED_INPUT_FILE
)

approved_data = remove_index_columns(
    approved_data
)

# Convert the observed approved-borrower outcomes
approved_data["reward"] = approved_data[
    "reward"
].map(
    {
        0: "Default",
        1: "Repaid",
    }
)

if approved_data["reward"].isna().any():
    raise ValueError(
        "The approved reward column contains values "
        "other than 0 and 1."
    )

print("Approved outcome counts:")
print(approved_data["reward"].value_counts())

print(
    "\nNumber of approved borrowers:",
    len(approved_data),
)


# --------------------------------------------------
# 4. Load denied applicants
# --------------------------------------------------

denied_data = pd.read_csv(
    DENIED_INPUT_FILE
)

denied_data = remove_index_columns(
    denied_data
)

print(
    "Number of denied applicants:",
    len(denied_data),
)

# The reward values in this file are placeholders.
# They are not observed default outcomes.
if "reward" in denied_data.columns:
    denied_data = denied_data.drop(
        columns="reward"
    )


# --------------------------------------------------
# 5. Separate approved predictors and outcome
# --------------------------------------------------

x_approved = approved_data.drop(
    columns="reward"
)

y_approved = approved_data["reward"]

predictor_names = x_approved.columns.tolist()


# --------------------------------------------------
# 6. Confirm that the denied file has the same predictors
# --------------------------------------------------

missing_denied_predictors = [
    column
    for column in predictor_names
    if column not in denied_data.columns
]

if missing_denied_predictors:
    raise ValueError(
        "The denied dataset is missing these predictors: "
        + ", ".join(missing_denied_predictors)
    )

# Put denied predictors in exactly the same order
# as the approved predictors.
x_denied = denied_data[
    predictor_names
].copy()


# --------------------------------------------------
# 7. Check for missing values
# --------------------------------------------------

if x_approved.isna().any().any():
    missing_columns = x_approved.columns[
        x_approved.isna().any()
    ].tolist()

    raise ValueError(
        "Missing approved predictor values found in: "
        + ", ".join(missing_columns)
    )

if x_denied.isna().any().any():
    missing_columns = x_denied.columns[
        x_denied.isna().any()
    ].tolist()

    raise ValueError(
        "Missing denied predictor values found in: "
        + ", ".join(missing_columns)
    )


# --------------------------------------------------
# 8. Identify numeric and categorical predictors
# --------------------------------------------------

numeric_predictors = x_approved.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_predictors = [
    column
    for column in predictor_names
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
# 9. Define preprocessing
# --------------------------------------------------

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

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
)


# --------------------------------------------------
# 10. Build the final KNN model
# --------------------------------------------------

knn_final_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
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


# --------------------------------------------------
# 11. Train on all approved borrowers
# --------------------------------------------------

start_time = time.time()

print(
    f"\nTraining final KNN model with k={BEST_K} "
    "on all approved borrowers..."
)

knn_final_model.fit(
    x_approved,
    y_approved,
)

training_minutes = (
    time.time() - start_time
) / 60

print(
    f"Finished fitting in "
    f"{training_minutes:.2f} minutes."
)


# --------------------------------------------------
# 12. Predict denied applicants
# --------------------------------------------------

prediction_start_time = time.time()

print(
    "\nCalculating denied applicants' "
    "default probabilities..."
)

denied_probabilities = (
    knn_final_model.predict_proba(
        x_denied
    )
)

class_names = knn_final_model.named_steps[
    "knn"
].classes_

default_column = np.where(
    class_names == "Default"
)[0][0]

denied_default_probability = (
    denied_probabilities[
        :,
        default_column,
    ]
)

prediction_minutes = (
    time.time() - prediction_start_time
) / 60

print(
    f"Finished predicting in "
    f"{prediction_minutes:.2f} minutes."
)


# --------------------------------------------------
# 13. Create output dataset
# --------------------------------------------------

knn_denied_results = denied_data.copy()

knn_denied_results.insert(
    0,
    "denied_row_id",
    np.arange(
        1,
        len(knn_denied_results) + 1,
    ),
)

knn_denied_results[
    "approval_status"
] = "Denied"

knn_denied_results[
    "knn_default_probability"
] = denied_default_probability


# --------------------------------------------------
# 14. Verify and summarize predictions
# --------------------------------------------------

missing_probabilities = knn_denied_results[
    "knn_default_probability"
].isna().sum()

print(
    "\nMissing probabilities:",
    missing_probabilities,
)

if missing_probabilities != 0:
    raise RuntimeError(
        "Some denied applicants did not receive "
        "a default probability."
    )

print(
    "\nDenied default-probability summary:"
)

print(
    knn_denied_results[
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


# --------------------------------------------------
# 15. Save results
# --------------------------------------------------

knn_denied_results.to_csv(
    OUTPUT_FILE,
    index=False,
)

total_minutes = (
    time.time() - start_time
) / 60

print(
    "\nSaved results to:",
    os.path.abspath(OUTPUT_FILE),
)

print(
    f"Total running time: "
    f"{total_minutes:.2f} minutes."
)