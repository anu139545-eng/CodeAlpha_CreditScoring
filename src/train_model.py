
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "german.data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Dataset columns
columns = [
    "checking_status", "duration", "credit_history",
    "purpose", "credit_amount", "savings_status",
    "employment", "installment_rate", "personal_status",
    "other_parties", "residence_since", "property_magnitude",
    "age", "other_payment_plans", "housing",
    "existing_credits", "job", "num_dependents",
    "own_telephone", "foreign_worker", "credit_risk"
]

# Load dataset
df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=columns)

df["credit_risk"] = df["credit_risk"].map({
    1: "Good",
    2: "Bad"
})

# Separate features and target
X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

# Identify column types
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Machine learning models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)

    bad_index = list(pipeline.classes_).index("Bad")
    bad_probabilities = probabilities[:, bad_index]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="Bad", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="Bad", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="Bad", zero_division=0
    )
    auc = roc_auc_score(
        (y_test == "Bad").astype(int),
        bad_probabilities
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[name] = pipeline

    print(f"\n{name}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

# Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score", ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Select best model using Bad-class F1 score
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_credit_model.joblib"
)

# Save confusion matrix for selected model
best_predictions = best_model.predict(X_test)

matrix = confusion_matrix(
    y_test,
    best_predictions,
    labels=["Good", "Bad"]
)

matrix_df = pd.DataFrame(
    matrix,
    index=["Actual Good", "Actual Bad"],
    columns=["Predicted Good", "Predicted Bad"]
)

matrix_df.to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

print("\n------------------------------")
print("MODEL TRAINING COMPLETED!")
print("------------------------------")
print("Best Model:", best_name)
print("\nModel Comparison:")
print(results_df.to_string(index=False))
print("\nSaved model: models/best_credit_model.joblib")
print("Saved results: outputs/model_comparison.csv")
print("Saved confusion matrix: outputs/confusion_matrix.csv")
