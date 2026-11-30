
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.metrics import roc_curve, auc

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "german.data"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load model comparison
results = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")

# 1. Accuracy comparison
plt.figure(figsize=(9, 5))
sns.barplot(data=results, x="Model", y="Accuracy")
plt.title("Credit Risk Model Accuracy Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy_comparison.png", dpi=300)
plt.close()

# 2. Precision, Recall and F1-score
metrics = results.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(10, 6))
sns.barplot(data=metrics, x="Model", y="Score", hue="Metric")
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "performance_comparison.png", dpi=300)
plt.close()

# 3. Confusion matrix
matrix = pd.read_csv(
    OUTPUT_DIR / "confusion_matrix.csv",
    index_col=0
)

plt.figure(figsize=(7, 5))
sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
plt.close()

# 4. ROC curve for the saved model
columns = [
    "checking_status", "duration", "credit_history",
    "purpose", "credit_amount", "savings_status",
    "employment", "installment_rate", "personal_status",
    "other_parties", "residence_since", "property_magnitude",
    "age", "other_payment_plans", "housing",
    "existing_credits", "job", "num_dependents",
    "own_telephone", "foreign_worker", "credit_risk"
]

df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=columns)
df["credit_risk"] = df["credit_risk"].map({1: "Good", 2: "Bad"})

X = df.drop("credit_risk", axis=1)
y = (df["credit_risk"] == "Bad").astype(int)

# Recreate the same test split used during training
from sklearn.model_selection import train_test_split

_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=df["credit_risk"]
)

model = joblib.load(MODEL_DIR / "best_credit_model.joblib")
bad_index = list(model.classes_).index("Bad")
probabilities = model.predict_proba(X_test)[:, bad_index]

fpr, tpr, _ = roc_curve(y_test, probabilities)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Credit Risk Prediction")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=300)
plt.close()

print("All visualizations generated successfully!")

print("\nGenerated files:")
print("1. accuracy_comparison.png")
print("2. performance_comparison.png")
print("3. confusion_matrix.png")
print("4. roc_curve.png")
