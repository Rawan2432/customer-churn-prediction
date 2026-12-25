"""
Customer churn prediction: Logistic Regression vs Random Forest.

Steps:
1. Load the synthetic dataset (run generate_data.py first, or this script
   generates it automatically if the CSV is missing).
2. Split into train/test sets (stratified, so both keep the churn rate).
3. Preprocess with a scikit-learn Pipeline:
   - numeric features  -> median imputation + standard scaling
   - categorical ones  -> most-frequent imputation + one-hot encoding
4. Train both models, evaluate on the test set with accuracy, precision,
   recall, F1 and ROC-AUC, and print the confusion matrix.
5. Show the Random Forest feature importances (what drives churn?).
6. Save a summary to results/results.md.

Run:  python churn_model.py
"""

import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/customers.csv"
RESULTS_PATH = "results/results.md"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "usage_gb",
    "support_tickets",
]
CATEGORICAL_FEATURES = [
    "gender",
    "partner",
    "dependents",
    "contract",
    "internet_service",
    "online_security",
    "tech_support",
    "streaming_tv",
    "payment_method",
    "paperless_billing",
]


def load_data():
    """Load the dataset, generating it first if it does not exist yet."""
    if not os.path.exists(DATA_PATH):
        from generate_data import generate

        os.makedirs("data", exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
        print(f"Generated {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def build_preprocessor():
    """One preprocessing recipe shared by both models (fair comparison)."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name, model, X_test, y_test):
    """Predict on the test set and collect the classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }


def main():
    df = load_data()
    print(f"Dataset: {len(df)} customers, churn rate {df['churn'].mean():.1%}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["churn"]

    # Stratified split keeps the same churn rate in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    fitted = {}
    for name, estimator in models.items():
        # The full pipeline: preprocessing + model, fitted on train only,
        # so no information leaks from the test set into training.
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        results.append(evaluate(name, pipeline, X_test, y_test))

    # --- Report ------------------------------------------------------------
    lines = []
    lines.append("# Customer Churn Prediction — Results\n")
    lines.append(
        f"Dataset: {len(df)} synthetic customers, churn rate "
        f"{df['churn'].mean():.1%}. Train/test split: "
        f"{len(X_train)}/{len(X_test)} rows (stratified).\n"
    )
    lines.append("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['model']} | {r['accuracy']:.3f} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} |"
        )
    lines.append("")

    for r in results:
        cm = r["confusion_matrix"]
        lines.append(f"## {r['model']} — confusion matrix (test set)\n")
        lines.append("|  | Predicted: stay | Predicted: churn |")
        lines.append("|---|---|---|")
        lines.append(f"| Actual: stay | {cm[0][0]} | {cm[0][1]} |")
        lines.append(f"| Actual: churn | {cm[1][0]} | {cm[1][1]} |")
        lines.append("")

    # Feature importances from the Random Forest: which signals matter most?
    rf = fitted["Random Forest"]
    feature_names = rf.named_steps["preprocess"].get_feature_names_out()
    importances = rf.named_steps["model"].feature_importances_
    top = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=False)
        .head(10)
    )
    lines.append("## Top 10 churn drivers (Random Forest feature importance)\n")
    lines.append("| Feature | Importance |")
    lines.append("|---|---|")
    for feature, importance in top.items():
        clean = feature.replace("num__", "").replace("cat__", "")
        lines.append(f"| {clean} | {importance:.3f} |")
    lines.append("")

    os.makedirs("results", exist_ok=True)
    report = "\n".join(lines)
    with open(RESULTS_PATH, "w") as f:
        f.write(report)

    print("\n" + report)
    print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
