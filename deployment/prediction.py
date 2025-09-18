# 2_Prediction.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Main function
def run():
    st.title("Personal Loan Prediction App")
    st.write("Enter customer data to predict the likelihood of receiving a Personal Loan.")
    st.markdown("---")

    # Get the script directory path
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Combine directory with model filename
    filename = os.path.join(base_dir, 'best_tuned_model.pkl')
    
    # Load pipeline
    try:
        loaded_model = joblib.load(filename)
    except FileNotFoundError:
        st.error(f"Model file not found at: {filename}")
        loaded_model = None  # Set to None if model cannot be loaded

    # Section for user input
    st.header("Customer Input Data")
    st.subheader('Personal Information')

    # Input categorical numerical features
    age = st.number_input('Age (years)', min_value=16, max_value=70, value=20, step=1, help='Customer Age')
    education = st.selectbox("Last Education", [1, 2, 3])
    st.markdown("**Note:** 1 = Undergraduate, 2 = Graduate, 3 = Professional")
    family = st.selectbox("Number of Family Members", [1, 2, 3, 4])

    st.subheader('Financial and Employment Data')
    # Input numerical features
    income = st.number_input("Income (in $ thousands)", min_value=0.0, step=1.0)
    ccavg_value = st.number_input("Average Monthly Credit Card Spending (CCAvg, in $ thousands)", min_value=0.0, step=0.1)
    mortgage = st.number_input("Mortgage Value (in $ thousands)", min_value=0.0, step=1.0)
    experience = st.number_input("Work Experience (years)", min_value=0)
    
    # Input binary features
    st.subheader('Do you have other bank products?')
    securities = st.selectbox("Securities Account (0: No, 1: Yes)", [0, 1])
    cd_account = st.selectbox("Certificate of Deposit (0: No, 1: Yes)", [0, 1])
    online = st.selectbox("Online Service (0: No, 1: Yes)", [0, 1])
    creditcard = st.selectbox("Credit Card (0: No, 1: Yes)", [0, 1])

    # --- Prediction Button ---
    st.markdown("---")
    if st.button("Predict"):
        data_input = pd.DataFrame({
            'ID': [0],  # not needed for processing
            'Age': [0],  # not needed for processing
            'Experience': [experience],
            'Income': [income],
            'ZIP Code': [0],  # not needed for processing
            'Family': [family],
            'CCAvg': [ccavg_value],
            'Education': [education],
            'Mortgage': [mortgage],
            'Personal Loan': [0],  # Placeholder
            'Securities Account': [securities],
            'CD Account': [cd_account],
            'Online': [online],
            'CreditCard': [creditcard]
        })

        # Preprocessing
        data_for_prediction = data_input.drop(['ID', 'Age', 'ZIP Code', 'Personal Loan'], axis=1)
        data_for_prediction['Family'] = data_for_prediction['Family'].astype(str)

        # Prediction
        prediction = loaded_model.predict(data_for_prediction)

        # Result
        st.subheader("Prediction Result")
        if prediction[0] == 1:
            st.success(f"This customer is predicted to **be granted** a Personal Loan 🎉")
        else:
            st.info(f"This customer is predicted to **not be granted** a Personal Loan 😔")


if __name__ == "__main__":
    run()