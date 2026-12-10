import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss
)


approved_predictions = pd.read_csv(
    "rf_approved_out_of_fold_probabilities.csv"
)

actual_default = (
    approved_predictions["reward"] == 0
).astype(int).to_numpy()

predicted_default = pd.to_numeric(
    approved_predictions[
        "rf_oof_prob_default"
    ]
).to_numpy()


actual_default_rate = actual_default.mean()

mean_predicted_default = (
    predicted_default.mean()
)

overall_calibration_gap = (
    actual_default_rate
    - mean_predicted_default
)


brier_score = brier_score_loss(
    actual_default,
    predicted_default
)

baseline_probabilities = np.full(
    len(actual_default),
    actual_default_rate
)

baseline_brier_score = brier_score_loss(
    actual_default,
    baseline_probabilities
)


clipped_probability = np.clip(
    predicted_default,
    1e-15,
    1 - 1e-15
)

rf_log_loss = log_loss(
    actual_default,
    clipped_probability,
    labels=[0, 1]
)

baseline_log_loss = log_loss(
    actual_default,
    baseline_probabilities,
    labels=[0, 1]
)


number_of_bins = 20

calibration_data = pd.DataFrame(
    {
        "actual_default": actual_default,
        "predicted_default": predicted_default
    }
)

calibration_data["bin"] = pd.qcut(
    calibration_data[
        "predicted_default"
    ].rank(
        method="first"
    ),
    q=number_of_bins,
    labels=False
)

calibration_bins = (
    calibration_data
    .groupby("bin")
    .agg(
        number_of_applicants=(
            "actual_default",
            "size"
        ),
        mean_predicted_probability=(
            "predicted_default",
            "mean"
        ),
        actual_default_rate=(
            "actual_default",
            "mean"
        )
    )
    .reset_index()
)

calibration_bins[
    "absolute_calibration_gap"
] = np.abs(
    calibration_bins[
        "actual_default_rate"
    ]
    -
    calibration_bins[
        "mean_predicted_probability"
    ]
)

calibration_bins[
    "weight"
] = (
    calibration_bins[
        "number_of_applicants"
    ]
    /
    len(calibration_data)
)

expected_calibration_error = np.sum(
    calibration_bins["weight"]
    *
    calibration_bins[
        "absolute_calibration_gap"
    ]
)


print(
    "Actual overall default rate:",
    f"{actual_default_rate:.6f}"
)

print(
    "Mean predicted default probability:",
    f"{mean_predicted_default:.6f}"
)

print(
    "Overall calibration gap:",
    f"{overall_calibration_gap:+.6f}"
)

print()

print(
    "Random forest Brier score:",
    f"{brier_score:.6f}"
)

print(
    "Baseline Brier score:",
    f"{baseline_brier_score:.6f}"
)

print(
    "Brier score improvement:",
    f"{baseline_brier_score - brier_score:.6f}"
)

print()

print(
    "Random forest log loss:",
    f"{rf_log_loss:.6f}"
)

print(
    "Baseline log loss:",
    f"{baseline_log_loss:.6f}"
)

print(
    "Log loss improvement:",
    f"{baseline_log_loss - rf_log_loss:.6f}"
)

print()

print(
    "Expected calibration error:",
    f"{expected_calibration_error:.6f}"
)

print(
    "\nCalibration bins:"
)

print(
    calibration_bins.to_string(
        index=False,
        formatters={
            "mean_predicted_probability":
                lambda value: f"{value:.6f}",
            "actual_default_rate":
                lambda value: f"{value:.6f}",
            "absolute_calibration_gap":
                lambda value: f"{value:.6f}",
            "weight":
                lambda value: f"{value:.4f}"
        }
    )
)