
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "german.data"

# Column names
columns = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_rate",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "credit_risk"
]

def load_dataset():
    # Read dataset
    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=columns
    )

    # Convert target values
    df["credit_risk"] = df["credit_risk"].map({
        1: "Good",
        2: "Bad"
    })

    # Check missing values
    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)
    print("\nMissing values:", df.isnull().sum().sum())
    print("\nCredit Risk Distribution:")
    print(df["credit_risk"].value_counts())

    return df


if __name__ == "__main__":
    data = load_dataset()
    print("\nFirst 5 records:")
    print(data.head())
