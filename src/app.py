
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "german.data"
MODEL_PATH = BASE_DIR / "models" / "best_credit_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="CreditWise | Credit Risk Analyzer",
    page_icon="💳",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    columns = [
        "checking_status", "duration", "credit_history",
        "purpose", "credit_amount", "savings_status",
        "employment", "installment_rate", "personal_status",
        "other_parties", "residence_since", "property_magnitude",
        "age", "other_payment_plans", "housing",
        "existing_credits", "job", "num_dependents",
        "own_telephone", "foreign_worker", "credit_risk"
    ]

    df = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None,
        names=columns
    )

    df["credit_risk"] = df["credit_risk"].map({
        1: "Good",
        2: "Bad"
    })

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()

# Sidebar
st.sidebar.title("💳 CreditWise")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Model Performance", "Credit Prediction"]
)

st.sidebar.info(
    "Educational machine learning project using "
    "the UCI German Credit dataset."
)

# Dashboard
if page == "Dashboard":

    st.title("💳 CreditWise")
    st.subheader("Explainable Credit Risk Analyzer")

    st.write(
        "An interactive machine learning system that "
        "analyzes historical financial data and estimates "
        "credit risk."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Good Credit Records", (df["credit_risk"] == "Good").sum())
    col3.metric("Bad Credit Records", (df["credit_risk"] == "Bad").sum())

    st.divider()

    st.subheader("Credit Risk Distribution")

    distribution = df["credit_risk"].value_counts()
    st.bar_chart(distribution)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.caption(
        "Dataset: UCI Statlog German Credit Data. "
        "Historical data may contain bias and limitations."
    )

# Model Performance
elif page == "Model Performance":

    st.title("📊 Model Performance")

    results = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")

    st.subheader("Model Comparison")
    st.dataframe(results, use_container_width=True)

    st.subheader("Accuracy Comparison")
    st.image(
        str(OUTPUT_DIR / "accuracy_comparison.png"),
        use_container_width=True
    )

    st.subheader("Precision, Recall and F1-score")
    st.image(
        str(OUTPUT_DIR / "performance_comparison.png"),
        use_container_width=True
    )

    st.subheader("Confusion Matrix")
    st.image(
        str(OUTPUT_DIR / "confusion_matrix.png"),
        use_container_width=True
    )

    st.subheader("ROC Curve")
    st.image(
        str(OUTPUT_DIR / "roc_curve.png"),
        use_container_width=True
    )

# Credit Prediction
elif page == "Credit Prediction":

    st.title("🔍 Credit Risk Prediction")

    st.warning(
        "This tool is for educational demonstration only. "
        "It must not be used to approve or reject real loan applications."
    )

    st.write("Enter the applicant details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            checking_status = st.selectbox(
                "Checking Account Status",
                ["A11", "A12", "A13", "A14"]
            )

            duration = st.number_input(
                "Credit Duration (months)",
                min_value=4,
                max_value=72,
                value=12
            )

            credit_history = st.selectbox(
                "Credit History",
                ["A30", "A31", "A32", "A33", "A34"]
            )

            purpose = st.selectbox(
                "Loan Purpose",
                [
                    "A40", "A41", "A42", "A43", "A44",
                    "A45", "A46", "A48", "A49", "A410"
                ]
            )

            credit_amount = st.number_input(
                "Credit Amount",
                min_value=250,
                max_value=20000,
                value=3000
            )

            savings_status = st.selectbox(
                "Savings Status",
                ["A61", "A62", "A63", "A64", "A65"]
            )

            employment = st.selectbox(
                "Employment",
                ["A71", "A72", "A73", "A74", "A75"]
            )

            installment_rate = st.selectbox(
                "Installment Rate",
                [1, 2, 3, 4]
            )

            personal_status = st.selectbox(
                "Personal Status",
                ["A91", "A92", "A93", "A94", "A95"]
            )

            other_parties = st.selectbox(
                "Other Parties",
                ["A101", "A102", "A103"]
            )

        with col2:
            residence_since = st.selectbox(
                "Years at Current Residence",
                [1, 2, 3, 4]
            )

            property_magnitude = st.selectbox(
                "Property Type",
                ["A121", "A122", "A123", "A124"]
            )

            age = st.number_input(
                "Age",
                min_value=19,
                max_value=75,
                value=30
            )

            other_payment_plans = st.selectbox(
                "Other Payment Plans",
                ["A141", "A142", "A143"]
            )

            housing = st.selectbox(
                "Housing",
                ["A151", "A152", "A153"]
            )

            existing_credits = st.selectbox(
                "Existing Credits",
                [1, 2, 3, 4]
            )

            job = st.selectbox(
                "Job Type",
                ["A171", "A172", "A173", "A174"]
            )

            num_dependents = st.selectbox(
                "Number of Dependents",
                [1, 2]
            )

            own_telephone = st.selectbox(
                "Telephone",
                ["A191", "A192"]
            )

            foreign_worker = st.selectbox(
                "Foreign Worker",
                ["A201", "A202"]
            )

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "checking_status": checking_status,
            "duration": duration,
            "credit_history": credit_history,
            "purpose": purpose,
            "credit_amount": credit_amount,
            "savings_status": savings_status,
            "employment": employment,
            "installment_rate": installment_rate,
            "personal_status": personal_status,
            "other_parties": other_parties,
            "residence_since": residence_since,
            "property_magnitude": property_magnitude,
            "age": age,
            "other_payment_plans": other_payment_plans,
            "housing": housing,
            "existing_credits": existing_credits,
            "job": job,
            "num_dependents": num_dependents,
            "own_telephone": own_telephone,
            "foreign_worker": foreign_worker
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)
        bad_probability = probabilities[classes.index("Bad")]
        good_probability = probabilities[classes.index("Good")]

        st.subheader("Prediction Result")

        if prediction == "Good":
            st.success("Model Prediction: Good Credit Risk")
        else:
            st.error("Model Prediction: Bad Credit Risk")

        col1, col2 = st.columns(2)

        col1.metric(
            "Estimated Good Risk Probability",
            f"{good_probability * 100:.2f}%"
        )

        col2.metric(
            "Estimated Bad Risk Probability",
            f"{bad_probability * 100:.2f}%"
        )

        st.caption(
            "These are model estimates, not verified financial "
            "facts or recommendations."
        )
