import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Load your trained ML model
# -----------------------------
model = joblib.load("fintech_xgb_model.pkl")

st.title("Fintech Customer Enrollment Prediction")
st.write("Fill the customer details below to predict if the user will enroll.")

# ----------------------------------
# 1. Sidebar User Input Form
# ----------------------------------
st.sidebar.header("Customer Input Features")

def user_input():
    # Put ONLY the features used in your model
    # Add all 48 features if needed

    age = st.sidebar.number_input("Age", 18, 100, 30)
    income = st.sidebar.number_input("Monthly Income", 0, 1000000, 50000)
    credit_score = st.sidebar.number_input("Credit Score", 300, 900, 650)
    days_since_first_open = st.sidebar.number_input("Days since first app open", 0, 365, 10)
    num_sessions = st.sidebar.number_input("Number of app sessions", 0, 500, 5)

    # IMPORTANT:
    # Add all features your XGB model was trained on
    # Example is small — replace with your actual column names

    data = {
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "days_since_first_open": days_since_first_open,
        "num_sessions": num_sessions
    }

    return pd.DataFrame([data])

input_df = user_input()

# ----------------------------------
# 2. Show input for verification
# ----------------------------------
st.subheader("Customer Input Data")
st.dataframe(input_df)

# ----------------------------------
# 3. Prediction
# ----------------------------------
if st.button("Predict Enrollment"):
    prediction = model.predict(input_df)
    pred_prob = model.predict_proba(input_df)[0][1]

    if prediction[0] == 1:
        st.success(f"User is **likely to ENROLL** (Probability: {pred_prob:.2f})")
    else:
        st.error(f"User is **unlikely to enroll** (Probability: {pred_prob:.2f})")
