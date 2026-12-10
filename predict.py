import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/random_forest.pkl")

# Take applicant details
print("LOAN ELIGIBILITY PREDICTION")

gender = input("Gender (Male/Female): ")
married = input("Married (Yes/No): ")
dependents = input("Dependents (0/1/2/3+): ")
education = input("Education (Graduate/Not Graduate): ")
self_employed = input("Self Employed (Yes/No): ")
applicant_income = float(input("Applicant Income: "))
coapplicant_income = float(input("Coapplicant Income: "))
loan_amount = float(input("Loan Amount: "))
loan_term = float(input("Loan Amount Term: "))
credit_history = float(input("Credit History (1/0): "))
property_area = input("Property Area (Urban/Rural/Semiurban): ")

data = pd.DataFrame([{
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history,
    "Property_Area": property_area
}])

prediction = model.predict(data)

if prediction[0] == 1:
    print("Loan Approved!")
else:
    print("Loan Not Approved!")