import pandas as pd
import numpy as np

RANDOM_SEED = 42

TRAIN_FILE = "data/iris_train_clean.csv"
TEST_FILE = "data/iris_test_clean.csv"

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

rng = np.random.default_rng(RANDOM_SEED)

train_df["location"] = rng.integers(0, 2, size=len(train_df))
test_df["location"] = rng.integers(0, 2, size=len(test_df))

train_df.to_csv("data/iris_train.csv", index=False)
test_df.to_csv("data/iris_test.csv", index=False)

print("Training data:")
print(train_df.head())
print("\nLocation distribution:")
print(train_df["location"].value_counts().sort_index())

print("\nTest data:")
print(test_df.head())
print("\nLocation distribution:")
print(test_df["location"].value_counts().sort_index())
