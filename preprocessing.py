
# ==========================================
# LOAN ELIGIBILITY PREDICTION
# DATA PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np

# Step 1: Load Dataset

data = pd.read_csv("dataset/train.csv")

print("Original Dataset Shape:", data.shape)

# Step 2: Check Missing Values

print("\nMissing Values Before Cleaning:")
print(data.isnull().sum())

# Step 3: Remove Loan_ID

data = data.drop("Loan_ID", axis=1)

# Step 4: Handle Missing Categorical Values

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed"
]

for column in categorical_columns:
    data[column] = data[column].fillna(data[column].mode()[0])

# Step 5: Handle Missing Numerical Values

numerical_columns = [
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

for column in numerical_columns:
    data[column] = data[column].fillna(data[column].median())

# Step 6: Handle Dependents Value

data["Dependents"] = data["Dependents"].replace(
    "3+", "3"
)

# Step 7: Check Missing Values Again

print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Step 8: Display Cleaned Dataset

print("\nCleaned Dataset:")
print(data.head())

print("\nFinal Dataset Shape:")
print(data.shape)

# Step 9: Save Cleaned Dataset

data.to_csv("dataset/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
