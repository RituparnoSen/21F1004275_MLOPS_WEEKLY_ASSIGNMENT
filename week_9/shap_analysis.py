import os

import matplotlib.pyplot as plt
import pandas as pd
import shap

from sklearn.ensemble import RandomForestClassifier


RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

TARGET_COLUMN = "target"

OUTPUT_DIR = "shap_plots"


# Load data
train_df = pd.read_csv("data/iris_train.csv")

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET_COLUMN]


# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_SEED,
)

model.fit(X_train, y_train)


# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Explain the full training dataset
shap_values = explainer.shap_values(X_train)


os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 60)
print("IRIS SHAP EXPLAINABILITY ANALYSIS")
print("=" * 60)

print("\nSHAP value structure:")
print(type(shap_values))

if isinstance(shap_values, list):
    print("Number of classes:", len(shap_values))
    for i, values in enumerate(shap_values):
        print(f"Class {i} SHAP shape: {values.shape}")
else:
    print("SHAP shape:", shap_values.shape)


class_names = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


# Generate a summary plot for each class
for class_index in range(3):

    print(
        f"\nGenerating SHAP summary plot for "
        f"class {class_index} ({class_names[class_index]})..."
    )

    if isinstance(shap_values, list):
        class_shap_values = shap_values[class_index]
    else:
        # Newer SHAP versions can return:
        # (samples, features, classes)
        class_shap_values = shap_values[:, :, class_index]

    plt.figure()

    shap.summary_plot(
        class_shap_values,
        X_train,
        show=False,
    )

    plt.title(
        f"SHAP Summary Plot - "
        f"Class {class_index} ({class_names[class_index]})"
    )

    plt.tight_layout()

    output_file = os.path.join(
        OUTPUT_DIR,
        f"shap_summary_class_{class_index}.png",
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_file}")


print("\nSHAP analysis completed successfully.")
