import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

TARGET_COLUMN = "target"


def poison_training_data(df, corruption_rate, seed=RANDOM_SEED):
    """
    Poison a portion of the training dataset.

    Each poisoned sample receives:
    - Random values for all four features.
    - A random class label from 0, 1, or 2.
    """

    poisoned_df = df.copy()

    rng = np.random.default_rng(seed)

    n_samples = len(poisoned_df)
    n_poison = int(round(n_samples * corruption_rate))

    if n_poison == 0:
        return poisoned_df, []

    poison_indices = rng.choice(
        poisoned_df.index,
        size=n_poison,
        replace=False,
    )

    random_features = rng.uniform(
        low=[4.0, 2.0, 1.0, 0.1],
        high=[8.0, 4.5, 7.0, 2.5],
        size=(n_poison, 4),
    )

    poisoned_df.loc[
        poison_indices,
        FEATURE_COLUMNS,
    ] = random_features

    random_labels = rng.integers(
        low=0,
        high=3,
        size=n_poison,
    )

    poisoned_df.loc[
        poison_indices,
        TARGET_COLUMN,
    ] = random_labels

    return poisoned_df, poison_indices


def main():
    input_path = "data/iris.csv"
    output_dir = "week_8/data"

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(input_path)

    print(f"Original dataset size: {len(df)}")

    # Create one fixed clean train/test split.
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df[TARGET_COLUMN],
    )

    print(f"Training samples: {len(train_df)}")
    print(f"Clean test samples: {len(test_df)}")

    # Save clean baseline datasets.
    train_df.to_csv(
        os.path.join(output_dir, "iris_train_clean.csv"),
        index=False,
    )

    test_df.to_csv(
        os.path.join(output_dir, "iris_test_clean.csv"),
        index=False,
    )

    print("\nSaved clean training and test datasets.")

    # Generate poisoned training variants.
    corruption_levels = [0.05, 0.10, 0.50]

    for level in corruption_levels:

        poisoned_train, poison_indices = poison_training_data(
            train_df,
            level,
            seed=RANDOM_SEED,
        )

        percentage = int(level * 100)

        output_path = os.path.join(
            output_dir,
            f"iris_train_poisoned_{percentage}.csv",
        )

        poisoned_train.to_csv(
            output_path,
            index=False,
        )

        print(
            f"\n{percentage}% poisoning:"
            f"\n  Training samples: {len(poisoned_train)}"
            f"\n  Poisoned samples: {len(poison_indices)}"
            f"\n  Clean samples: {len(poisoned_train) - len(poison_indices)}"
            f"\n  Output: {output_path}"
        )


if __name__ == "__main__":
    main()