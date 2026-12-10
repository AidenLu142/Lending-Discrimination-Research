import pandas as pd

from sklearn.model_selection import train_test_split


RANDOM_STATE = 123

data = pd.read_csv(
    "fintech_fair_decision_making_no_original_zero_rewards_cleaned.csv"
)

# Remove old saved index columns
if "X" in data.columns:
    data = data.drop(columns="X")

if "Unnamed: 0" in data.columns:
    data = data.drop(columns="Unnamed: 0")

# Convert outcomes to readable labels
data["reward"] = data["reward"].map(
    {
        0: "Default",
        1: "Repaid",
    }
)

# Recreate the same 60/20/20 split
training_data, remaining_data = train_test_split(
    data,
    train_size=0.60,
    stratify=data["reward"],
    random_state=RANDOM_STATE,
)

validation_data, test_data = train_test_split(
    remaining_data,
    train_size=0.50,
    stratify=remaining_data["reward"],
    random_state=RANDOM_STATE,
)


def show_counts(name, dataset):
    counts = dataset["reward"].value_counts()

    percentages = (
        dataset["reward"].value_counts(
            normalize=True
        )
        * 100
    )

    print(f"\n{name}")
    print("Total applicants:", len(dataset))

    print("\nCounts:")
    print(counts)

    print("\nPercentages:")
    print(percentages.round(4))


show_counts(
    "Training set",
    training_data,
)

show_counts(
    "Validation set",
    validation_data,
)

show_counts(
    "Test set",
    test_data,
)