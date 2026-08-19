import os

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import ks_2samp


FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

TRAIN_FILE = "data/iris_train.csv"
TEST_FILE = "data/iris_test.csv"
PRODUCTION_FILE = "data/iris_production_drifted.csv"

PLOT_DIR = "drift_plots"


# Load training and test data
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

# Create a simulated production dataset
production_df = test_df.copy()

# Introduce controlled feature drift
production_df["petal length (cm)"] += 0.8
production_df["petal width (cm)"] += 0.3

# Save simulated production data
production_df.to_csv(PRODUCTION_FILE, index=False)


print("=" * 60)
print("IRIS DATA DRIFT ANALYSIS")
print("=" * 60)

print("\nSimulated production data created:")
print(PRODUCTION_FILE)

print("\nFeature shifts:")
print("petal length (cm): +0.8")
print("petal width (cm):  +0.3")
print("sepal length (cm): unchanged")
print("sepal width (cm):  unchanged")


# Create output directory
os.makedirs(PLOT_DIR, exist_ok=True)


# KS test for each feature
results = []

print("\n" + "=" * 60)
print("KOLMOGOROV-SMIRNOV DRIFT TEST")
print("=" * 60)

for feature in FEATURE_COLUMNS:

    train_values = train_df[feature]
    production_values = production_df[feature]

    statistic, p_value = ks_2samp(
        train_values,
        production_values,
    )

    drift_detected = p_value < 0.05

    results.append(
        {
            "feature": feature,
            "ks_statistic": statistic,
            "p_value": p_value,
            "drift_detected": drift_detected,
        }
    )

    print(f"\nFeature: {feature}")
    print(f"KS statistic: {statistic:.4f}")
    print(f"P-value:      {p_value:.6f}")
    print(
        "Drift:        "
        + ("YES" if drift_detected else "NO")
    )


# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "drift_results.csv",
    index=False,
)

print("\n" + "=" * 60)
print("DRIFT SUMMARY")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to: drift_results.csv")


# Generate distribution plots
for feature in FEATURE_COLUMNS:

    plt.figure(figsize=(8, 5))

    plt.hist(
        train_df[feature],
        bins=10,
        alpha=0.6,
        label="Training",
    )

    plt.hist(
        production_df[feature],
        bins=10,
        alpha=0.6,
        label="Production",
    )

    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.title(f"Training vs Production: {feature}")
    plt.legend()

    safe_name = feature.replace(" ", "_").replace("(", "").replace(")", "")

    output_file = os.path.join(
        PLOT_DIR,
        f"{safe_name}.png",
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


print("\nDistribution plots saved to:", PLOT_DIR)
