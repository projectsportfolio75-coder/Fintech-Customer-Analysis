import streamlit as st
import pandas as pd
import joblib

# Load Model
model = joblib.load("fintech_xgb_model.pkl")

st.title("Fintech Enrollment Prediction")
st.write("Provide all user activity features below.")

# ----------------------------------------------------
# Define ALL 49 FEATURES EXPECTED BY THE TRAINED MODEL
# ----------------------------------------------------
feature_names = [
    'dayofweek', 'hour', 'age', 'numscreens', 'minigame', 'used_premium_feature',
    'liked', 'location', 'Institutions', 'VerifyPhone', 'BankVerification',
    'VerifyDateOfBirth', 'ProfilePage', 'VerifyCountry', 'Cycle', 'idscreen', 'Splash',
    'RewardsContainer', 'EditProfile', 'Finances', 'Alerts', 'Leaderboard',
    'VerifyMobile', 'VerifyHousing', 'RewardDetail', 'VerifyHousingAmount',
    'ProfileMaritalStatus', 'ProfileChildren ', 'ProfileEducation',
    'ProfileEducationMajor', 'Rewards', 'AccountView', 'VerifyAnnualIncome',
    'VerifyIncomeType', 'ProfileJobTitle', 'Login', 'ProfileEmploymentLength',
    'WebView', 'SecurityModal', 'ResendToken', 'TransactionList', 'NetworkFailure',
    'ListPicker', 'remain_screen_list', 'saving_screens_count', 'credit_screens_count',
    'cc_screens_count', 'loan_screens_count'
]

# ----------------------------------------------------
# Build Streamlit Inputs Dynamically
# ----------------------------------------------------
user_data = {}

st.header("Enter all Features")

for feature in feature_names:
    # Intelligent defaults based on type
    if feature in ['dayofweek', 'hour', 'age', 'numscreens', 'remain_screen_list',
                   'saving_screens_count', 'credit_screens_count', 'cc_screens_count',
                   'loan_screens_count']:
        user_data[feature] = st.number_input(feature, min_value=0, value=0)

    elif feature in ['minigame', 'used_premium_feature', 'liked']:
        user_data[feature] = st.selectbox(feature, [0, 1])

    elif feature in ['location', 'Institutions', 'VerifyPhone', 'BankVerification',
                     'VerifyDateOfBirth', 'ProfilePage', 'VerifyCountry', 'Cycle',
                     'idscreen', 'Splash', 'RewardsContainer', 'EditProfile',
                     'Finances', 'Alerts', 'Leaderboard', 'VerifyMobile',
                     'VerifyHousing', 'RewardDetail', 'VerifyHousingAmount',
                     'ProfileMaritalStatus', 'ProfileChildren ', 'ProfileEducation',
                     'ProfileEducationMajor', 'Rewards', 'AccountView',
                     'VerifyAnnualIncome', 'VerifyIncomeType', 'ProfileJobTitle',
                     'Login', 'ProfileEmploymentLength', 'WebView',
                     'SecurityModal', 'ResendToken', 'TransactionList',
                     'NetworkFailure', 'ListPicker']:
        user_data[feature] = st.selectbox(feature, [0, 1])

    else:
        user_data[feature] = st.number_input(feature, value=0)

# Convert to DataFrame
input_df = pd.DataFrame([user_data])

st.subheader("Input Data")
st.dataframe(input_df)

# ----------------------------------------------------
# Prediction
# ----------------------------------------------------
if st.button("Predict Enrollment"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.success(f"Likely to ENROLL (Probability: {prob:.2f})")
    else:
        st.error(f"Unlikely to Enroll (Probability: {prob:.2f})")
