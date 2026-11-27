
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_raw_dataframe
from src.preprocessing import build_preprocessor


# Output directory
OUTPUT = Path("results/explainability")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load original Cleveland dataset
df = load_raw_dataframe()

X = df.drop(columns=["target"])
y = df["target"]

# Reproduce original 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training patients:", len(X_train))
print("Testing patients:", len(X_test))

models = {
    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=4,
        random_state=42
    )
}

for name, model in models.items():

    print(f"\nRunning permutation importance: {name}")

    pipeline = Pipeline([
        ("preprocessing", build_preprocessor()),
        ("model", model)
    ])

    # Fit preprocessing ONLY on training patients
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    print(f"Test ROC-AUC: {auc:.4f}")

    # Permute original clinical features
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=30,
        random_state=42,
        n_jobs=1
    )

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )

    filename = name.lower().replace(" ", "_")

    importance.to_csv(
        OUTPUT / f"{filename}_importance.csv",
        index=False
    )

    # Publication-quality figure
    plot_data = importance.sort_values("importance_mean")

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        capsize=3
    )

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Mean decrease in ROC-AUC")
    ax.set_ylabel("Clinical feature")
    ax.set_title(f"{name}: Permutation Feature Importance")

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{filename}_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(importance.to_string(index=False))

print("\nExplainability experiment completed.")
