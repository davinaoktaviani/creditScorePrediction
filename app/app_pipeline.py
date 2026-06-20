import os
import sys
import urllib.request
from pathlib import Path

# Setup Root Directory
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.utils.io import load_artifact


@st.cache_resource
def load_pipeline():
    # Tentukan target lokasi folder dan file artifacts
    artifact_dir = ROOT_DIR / "artifacts"
    model_path = artifact_dir / "RandomForest.pkl"
    
    # 1. Pastikan folder 'artifacts' sudah terbuat di server/lokal
    os.makedirs(artifact_dir, exist_ok=True)
    
    # 2. Jika file model belum ada, download otomatis dari Google Drive
    if not os.path.exists(model_path):
        file_id = "1yXFBkYCRL9ZosR5bHk114EPQL2jbKbq4"
        download_url = f"https://docs.google.com/uc?export=download&id={file_id}"
        
        with st.spinner("Mengunduh model dari Google Drive (150MB)... Mohon tunggu sebentar."):
            try:
                urllib.request.urlretrieve(download_url, str(model_path))
            except Exception as e:
                st.error(f"Gagal mengunduh model dari Google Drive. Error: {e}")
                st.stop()
                
    # 3. Load artifact menggunakan fungsi utilitas bawaan project-mu
    try:
        return load_artifact(str(model_path))
    except FileNotFoundError:
        st.error("Model tidak ditemukan setelah proses unduh.")
        st.stop()


def main():

    st.title("Credit Score Prediction")

    # Memanggil fungsi load model dengan caching
    model = load_pipeline()

    # --- INPUT USER ---

    month = st.selectbox(
        "Month",
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August"
        ]
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=85,
        value=30
    )

    occupation = st.selectbox(
        "Occupation",
        [
            "Architect",
            "Lawyer",
            "Writer",
            "Teacher",
            "Media_Manager",
            "Entrepreneur",
            "Scientist",
            "Doctor",
            "Musician",
            "Journalist",
            "Mechanic",
            "Accountant",
            "Engineer",
            "Manager",
            "Developer"
        ]
    )

    annual_income = st.number_input(
        "Annual Income",
        min_value=0.0,
        value=50000.0
    )

    monthly_salary = st.number_input(
        "Monthly Inhand Salary",
        min_value=0.0,
        value=4000.0
    )

    num_bank_accounts = st.number_input(
        "Number of Bank Accounts",
        min_value=0,
        max_value=15,
        value=2
    )

    num_credit_card = st.number_input(
        "Number of Credit Cards",
        min_value=0,
        max_value=15,
        value=2
    )

    interest_rate = st.number_input(
        "Interest Rate",
        min_value=1,
        max_value=40,
        value=10
    )

    num_of_loan = st.number_input(
        "Number of Loans",
        min_value=0,
        max_value=15,
        value=1
    )

    delay_from_due_date = st.number_input(
        "Delay From Due Date",
        min_value=0,
        value=5
    )

    num_of_delayed_payment = st.number_input(
        "Number of Delayed Payments",
        min_value=0,
        max_value=30,
        value=2
    )

    changed_credit_limit = st.number_input(
        "Changed Credit Limit",
        min_value=-7.0,
        value=5.0
    )

    num_credit_inquiries = st.number_input(
        "Number of Credit Inquiries",
        min_value=0,
        max_value=20,
        value=2
    )

    credit_mix = st.selectbox(
        "Credit Mix",
        [
            "Bad",
            "Standard",
            "Good"
        ]
    )

    outstanding_debt = st.number_input(
        "Outstanding Debt",
        min_value=0.0,
        value=1000.0
    )

    credit_utilization_ratio = st.number_input(
        "Credit Utilization Ratio",
        min_value=0.0,
        value=30.0
    )

    credit_history_age = st.number_input(
        "Credit History Age (Months)",
        min_value=0,
        value=120
    )

    payment_of_min_amount = st.selectbox(
        "Payment Of Minimum Amount",
        [
            "Yes",
            "No"
        ]
    )

    total_emi = st.number_input(
        "Total EMI Per Month",
        min_value=0.0,
        value=500.0
    )

    amount_invested_monthly = st.number_input(
        "Amount Invested Monthly",
        min_value=0.0,
        value=300.0
    )

    payment_behaviour = st.selectbox(
        "Payment Behaviour",
        [
            "Low_spent_Medium_value_payments",
            "High_spent_Large_value_payments",
            "Low_spent_Large_value_payments",
            "Low_spent_Small_value_payments",
            "High_spent_Medium_value_payments",
            "High_spent_Small_value_payments"
        ]
    )

    monthly_balance = st.number_input(
        "Monthly Balance",
        value=500.0
    )

    # --- DATAFRAME PREPARATION ---

    data = {
        "Month": month,
        "Age": age,
        "Occupation": occupation,
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": monthly_salary,
        "Num_Bank_Accounts": num_bank_accounts,
        "Num_Credit_Card": num_credit_card,
        "Interest_Rate": interest_rate,
        "Num_of_Loan": num_of_loan,
        "Delay_from_due_date": delay_from_due_date,
        "Num_of_Delayed_Payment": num_of_delayed_payment,
        "Changed_Credit_Limit": changed_credit_limit,
        "Num_Credit_Inquiries": num_credit_inquiries,
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": outstanding_debt,
        "Credit_Utilization_Ratio": credit_utilization_ratio,
        "Credit_History_Age": credit_history_age,
        "Payment_of_Min_Amount": payment_of_min_amount,
        "Total_EMI_per_month": total_emi,
        "Amount_invested_monthly": amount_invested_monthly,
        "Payment_Behaviour": payment_behaviour,
        "Monthly_Balance": monthly_balance
    }

    df = pd.DataFrame([data])

    # --- PROSES PREDIKSI ---

    if st.button("Predict"):

        prediction = model.predict(df)[0]

        if prediction == "Good":
            st.success(
                f"Credit Score Prediction: {prediction}"
            )

        elif prediction == "Standard":
            st.warning(
                f"Credit Score Prediction: {prediction}"
            )

        else:
            st.error(
                f"Credit Score Prediction: {prediction}"
            )


if __name__ == "__main__":
    main()