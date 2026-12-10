import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


# --------------------------------------------------
# 1. Set random state
# --------------------------------------------------

RANDOM_STATE = 123


# --------------------------------------------------
# 2. Read and prepare the data
# --------------------------------------------------

knn_data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

# Equivalent to dplyr::select(-X)
if "X" in knn_data.columns:
    knn_data = knn_data.drop(columns="X")

# Convert reward labels
knn_data["reward"] = knn_data["reward"].map(
    {
        0: "Default",
        1: "Repaid",
    }
)

# Confirm that both outcome groups exist
print(knn_data["reward"].value_counts())


# --------------------------------------------------
# 3. Stratified 60% / 20% / 20% split
# --------------------------------------------------

training_data, remaining_data = train_test_split(
    knn_data,
    train_size=0.60,
    stratify=knn_data["reward"],
    random_state=RANDOM_STATE,
)

validation_data, test_data = train_test_split(
    remaining_data,
    train_size=0.50,
    stratify=remaining_data["reward"],
    random_state=RANDOM_STATE,
)

print("\nTraining outcome proportions:")
print(training_data["reward"].value_counts(normalize=True))

print("\nValidation outcome proportions:")
print(validation_data["reward"].value_counts(normalize=True))

print("\nTest outcome proportions:")
print(test_data["reward"].value_counts(normalize=True))


# --------------------------------------------------
# 4. Separate predictors and outcomes
# --------------------------------------------------

x_train = training_data.drop(columns="reward")
y_train = training_data["reward"]

x_validation = validation_data.drop(columns="reward")
y_validation = validation_data["reward"]

x_test = test_data.drop(columns="reward")
y_test = test_data["reward"]


# --------------------------------------------------
# 5. Identify numeric and categorical predictors
# --------------------------------------------------

numeric_predictors = x_train.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_predictors = [
    column
    for column in x_train.columns
    if column not in numeric_predictors
]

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
# 6. Unweighted log-loss function
# --------------------------------------------------

def calculate_log_loss(
    observed: pd.Series,
    probability: np.ndarray,
) -> float:
    """Calculate unweighted binary log loss."""

    probability = np.clip(
        probability,
        1e-15,
        1 - 1e-15,
    )

    observed_default = (
        observed.to_numpy() == "Default"
    ).astype(int)

    return float(
        -np.mean(
            observed_default * np.log(probability)
            + (1 - observed_default)
            * np.log(1 - probability)
        )
    )


# --------------------------------------------------
# 7. Candidate k values
# --------------------------------------------------

knn_k_values = np.arange(
    400,
    1050,
    50,
)

knn_validation_log_loss = np.zeros(
    len(knn_k_values)
)

knn_fits = []


# --------------------------------------------------
# 8. Train each candidate k
# --------------------------------------------------

for knn_i, current_k in enumerate(knn_k_values):

    knn_fit = Pipeline(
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
                    n_neighbors=int(current_k),
                    weights="uniform",
                    metric="minkowski",
                    p=2,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # Train only on the training set
    knn_fit.fit(
        x_train,
        y_train,
    )

    # Save the fitted model
    knn_fits.append(knn_fit)

    # Predict probabilities on the validation set
    validation_probabilities = knn_fit.predict_proba(
        x_validation
    )

    class_names = knn_fit.named_steps[
        "knn"
    ].classes_

    default_column = np.where(
        class_names == "Default"
    )[0][0]

    validation_default_probability = (
        validation_probabilities[:, default_column]
    )

    # Calculate unweighted validation log loss
    knn_validation_log_loss[knn_i] = (
        calculate_log_loss(
            observed=y_validation,
            probability=validation_default_probability,
        )
    )

    print(
        f"k = {current_k:3d}, "
        f"validation log loss = "
        f"{knn_validation_log_loss[knn_i]:.6f}"
    )


# --------------------------------------------------
# 9. Create and display results
# --------------------------------------------------

knn_results = pd.DataFrame(
    {
        "k": knn_k_values,
        "Validation_Log_Loss":
            knn_validation_log_loss,
    }
)

sorted_results = knn_results.sort_values(
    by="Validation_Log_Loss"
)

print("\nValidation results:")
print(sorted_results)


# --------------------------------------------------
# 10. Plot validation log loss
# --------------------------------------------------

plt.figure()

plt.plot(
    knn_results["k"],
    knn_results["Validation_Log_Loss"],
)

plt.xlabel("Number of Neighbors: k")
plt.ylabel("Validation Log Loss")
plt.title("KNN Validation Log Loss")

plt.show()


# --------------------------------------------------
# 11. Select the best k
# --------------------------------------------------

knn_best_index = int(
    np.argmin(knn_validation_log_loss)
)

knn_best_k = int(
    knn_results.iloc[
        knn_best_index
    ]["k"]
)

knn_best_validation_log_loss = float(
    knn_results.iloc[
        knn_best_index
    ]["Validation_Log_Loss"]
)

print("\nBest k:", knn_best_k)

print(
    "Best validation log loss:",
    knn_best_validation_log_loss,
)


# --------------------------------------------------
# 12. Retrieve the already-fitted best model
# --------------------------------------------------

knn_best_fit = knn_fits[
    knn_best_index
]


# --------------------------------------------------
# 13. Evaluate the selected model on the test set
# --------------------------------------------------

knn_test_probabilities = (
    knn_best_fit.predict_proba(x_test)
)

test_class_names = knn_best_fit.named_steps[
    "knn"
].classes_

default_column = np.where(
    test_class_names == "Default"
)[0][0]

knn_test_default_probability = (
    knn_test_probabilities[:, default_column]
)

knn_test_log_loss = calculate_log_loss(
    observed=y_test,
    probability=knn_test_default_probability,
)

print(
    "Final test log loss:",
    knn_test_log_loss,
)
