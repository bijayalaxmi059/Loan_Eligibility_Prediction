import streamlit as st
import pandas as pd
import joblib

st.title("Loan Eligibility Prediction")
st.write("Enter your details to check loan eligibility.")

st.subheader("Applicant Details")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Term", min_value=0)
credit_history = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox(
    "Property Area", 
    ["Urban", "Rural", "Semiurban"]
)
if st.button("Predict Loan Eligibility"):
    st.info("Prediction functionality will be connected next.")