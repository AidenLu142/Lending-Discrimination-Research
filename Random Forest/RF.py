import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


np.set_printoptions(suppress=True)

rf_data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

rf_data = rf_data.drop(
    columns=["X", "Unnamed: 0"],
    errors="ignore"
)

rf_data["reward"] = rf_data["reward"].map(
    {
        0: "Default",
        1: "Repaid"
    }
)

rf_data["gender"] = pd.Categorical(
    rf_data["gender"]
).codes


split_random_state = np.random.RandomState(123)

training_data, remaining_data = train_test_split(
    rf_data,
    test_size=0.40,
    stratify=rf_data["reward"],
    random_state=split_random_state
)

validation_data, test_data = train_test_split(
    remaining_data,
    test_size=0.50,
    stratify=remaining_data["reward"],
    random_state=split_random_state
)


def calculate_log_loss(
    observed: np.ndarray,
    probability: np.ndarray
) -> float:

    probability = np.clip(
        probability,
        1e-15,
        1 - 1e-15
    )

    return -np.mean(
        observed * np.log(probability) +
        (1 - observed) * np.log(1 - probability)
    )


def predict_repaid_vote_probability(
    model: RandomForestClassifier,
    predictor_data: pd.DataFrame
) -> np.ndarray:

    predictor_array = predictor_data.to_numpy()

    repaid_votes = np.zeros(
        predictor_array.shape[0]
    )

    for tree in model.estimators_:
        repaid_votes += tree.predict(
            predictor_array
        )

    return repaid_votes / len(
        model.estimators_
    )


predictor_columns = [
    column
    for column in training_data.columns
    if column != "reward"
]

training_predictors = training_data[
    predictor_columns
]

training_observed_repaid = (
    training_data["reward"] == "Repaid"
).astype(int)

validation_predictors = validation_data[
    predictor_columns
]

validation_observed_repaid = (
    validation_data["reward"] == "Repaid"
).astype(int).to_numpy()

test_predictors = test_data[
    predictor_columns
]

test_observed_repaid = (
    test_data["reward"] == "Repaid"
).astype(int).to_numpy()


rf_mtry_values = np.arange(
    2,
    3
)

validation_log_losses = np.zeros(
    len(rf_mtry_values)
)

best_validation_log_loss = np.inf
best_mtry = None
best_rf_fit = None

total_start_time = time.perf_counter()
number_of_models = len(rf_mtry_values)

for rf_i, current_mtry in enumerate(rf_mtry_values):

    model_start_time = time.perf_counter()

    print(
        f"\nStarting model {rf_i + 1}/{number_of_models}: "
        f"mtry = {current_mtry}",
        flush=True
    )

    current_rf_fit = RandomForestClassifier(
        n_estimators=5000,
        max_features=int(current_mtry),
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

    current_rf_fit.fit(
        training_predictors,
        training_observed_repaid
    )

    validation_prob_repaid = (
        predict_repaid_vote_probability(
            current_rf_fit,
            validation_predictors
        )
    )

    validation_log_losses[rf_i] = (
        calculate_log_loss(
            validation_observed_repaid,
            validation_prob_repaid
        )
    )

    if (
        validation_log_losses[rf_i]
        < best_validation_log_loss
    ):
        best_validation_log_loss = (
            validation_log_losses[rf_i]
        )

        best_mtry = int(current_mtry)
        best_rf_fit = current_rf_fit

    model_elapsed_time = (
        time.perf_counter() - model_start_time
    )

    total_elapsed_time = (
        time.perf_counter() - total_start_time
    )

    models_completed = rf_i + 1
    models_remaining = (
        number_of_models - models_completed
    )

    average_time_per_model = (
        total_elapsed_time / models_completed
    )

    estimated_remaining_time = (
        average_time_per_model * models_remaining
    )

    percent_completed = (
        100 * models_completed / number_of_models
    )

    print(
        f"Completed: {percent_completed:.1f}%\n"
        f"Current validation log loss: "
        f"{validation_log_losses[rf_i]:.6f}\n"
        f"Current best mtry: {best_mtry}\n"
        f"Current best validation log loss: "
        f"{best_validation_log_loss:.6f}\n"
        f"Time for this model: "
        f"{model_elapsed_time / 60:.2f} minutes\n"
        f"Total elapsed time: "
        f"{total_elapsed_time / 60:.2f} minutes\n"
        f"Estimated time remaining: "
        f"{estimated_remaining_time / 60:.2f} minutes",
        flush=True
    )

total_elapsed_time = (
    time.perf_counter() - total_start_time
)

print(
    f"\nTuning completed in "
    f"{total_elapsed_time / 60:.2f} minutes."
)

test_prob_repaid = (
    predict_repaid_vote_probability(
        best_rf_fit,
        test_predictors
    )
)

final_test_log_loss = calculate_log_loss(
    test_observed_repaid,
    test_prob_repaid
)


tuning_results = pd.DataFrame(
    {
        "mtry": rf_mtry_values,
        "validation_log_loss":
            validation_log_losses
    }
)


plt.plot(
    tuning_results["mtry"],
    tuning_results["validation_log_loss"],
    marker="o"
)

plt.xlabel("mtry")
plt.ylabel("Validation log loss")
plt.title("Random forest validation loss")
plt.show()


print(tuning_results.to_string(index=False))

print(
    {
        "best_mtry": best_mtry,
        "best_validation_log_loss":
            best_validation_log_loss,
        "final_test_log_loss":
            final_test_log_loss
    }
)