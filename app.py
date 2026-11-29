
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Page configuration
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

# Load trained models
lr_model = joblib.load("logistic_regression_model.pkl")
rf_model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")

# Sidebar navigation
st.sidebar.title("🛡️ FraudShield AI")

menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Model Comparison", "Fraud Detection", "About Project"]
)

# Dashboard
if menu == "Dashboard":

    st.title("🛡️ FraudShield AI")
    st.subheader("Credit Card Fraud Detection Using Machine Learning")

    st.write(
        "An intelligent system that uses Machine Learning "
        "to identify potentially fraudulent credit card transactions."
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "284,807")
    col2.metric("Input Features", "30")
    col3.metric("ML Models", "2")

# Model Comparison
elif menu == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    comparison_data = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Logistic Regression": [97.55, 6.10, 91.84, 11.44],
        "Random Forest": [99.95, 96.00, 73.47, 83.24]
    })

    st.subheader("Performance Metrics")

    st.dataframe(comparison_data, use_container_width=True)

    st.subheader("Model Comparison Graph")

    st.bar_chart(
        comparison_data.set_index("Metric")
    )

# Fraud Detection

# Fraud Detection
elif menu == "Fraud Detection":

    st.title("🔍 Credit Card Fraud Detection")

    st.write(
        "Upload a transaction CSV file to detect potentially fraudulent transactions."
    )

    model_choice = st.selectbox(
        "Select Machine Learning Model",
        ["Random Forest", "Logistic Regression"]
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        input_data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.dataframe(input_data.head())

        required_columns = [
            "Time",
            "V1", "V2", "V3", "V4", "V5", "V6", "V7",
            "V8", "V9", "V10", "V11", "V12", "V13", "V14",
            "V15", "V16", "V17", "V18", "V19", "V20",
            "V21", "V22", "V23", "V24", "V25", "V26",
            "V27", "V28", "Amount"
        ]

        if all(col in input_data.columns for col in required_columns):

            X_new = input_data[required_columns].copy()

            X_new[["Time", "Amount"]] = scaler.transform(
                X_new[["Time", "Amount"]]
            )

            if st.button("Predict Transactions"):

                if model_choice == "Random Forest":
                    predictions = rf_model.predict(X_new)
                else:
                    predictions = lr_model.predict(X_new)

                results = input_data.copy()

                results["Prediction"] = predictions
                results["Status"] = results["Prediction"].map({
                    0: "Legitimate",
                    1: "Potential Fraud"
                })

                st.subheader("Prediction Results")
                st.dataframe(results, use_container_width=True)

                fraud_count = int((predictions == 1).sum())
                normal_count = int((predictions == 0).sum())

                col1, col2 = st.columns(2)

                col1.metric("Legitimate Transactions", normal_count)
                col2.metric("Potential Fraud Transactions", fraud_count)

                st.bar_chart(
                    results["Status"].value_counts()
                )
                ###########################
                
                # Model Validation
                if "Class" in input_data.columns:

                    st.divider()
                    st.subheader("📊 Actual vs Predicted Evaluation")

                    actual = input_data["Class"]

                    accuracy = accuracy_score(actual, predictions)
                    precision = precision_score(actual, predictions, zero_division=0)
                    recall = recall_score(actual, predictions, zero_division=0)
                    f1 = f1_score(actual, predictions, zero_division=0)

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
                    col2.metric("Precision", f"{precision * 100:.2f}%")
                    col3.metric("Recall", f"{recall * 100:.2f}%")
                    col4.metric("F1-Score", f"{f1 * 100:.2f}%")

                    st.subheader("Confusion Matrix")

                    cm = confusion_matrix(actual, predictions, labels=[0, 1])

                    cm_data = pd.DataFrame(
                        cm,
                        index=["Actual Legitimate", "Actual Fraud"],
                        columns=["Predicted Legitimate", "Predicted Fraud"]
                    )

                    st.dataframe(cm_data, use_container_width=True)


        else:
            st.error(
                "Invalid CSV file! Please upload a dataset "
                "containing all 30 required features."
            )

# About Project
elif menu == "About Project":

    st.title("ℹ️ About FraudShield AI")

    st.write("""
    **Project:** Credit Card Fraud Detection Using Machine Learning

    **Algorithms Used:**
    - Logistic Regression
    - Random Forest Classifier

    **Dataset:** Credit Card Fraud Detection Dataset

    **Objective:** To identify potentially fraudulent credit card
    transactions using machine learning techniques.
    """)
    
    
    
    
    
#           python -m streamlit run app.py