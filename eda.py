
# ==========================================
# LOAN ELIGIBILITY PREDICTION
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load Cleaned Dataset

data = pd.read_csv("dataset/cleaned_data.csv")

# Create folder for saving graphs

os.makedirs("visualizations", exist_ok=True)

sns.set_style("whitegrid")

# 1. Loan Approval Distribution

plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.savefig("visualizations/loan_status.png")
plt.show()

# 2. Gender vs Loan Approval

plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Gender", hue="Loan_Status")
plt.title("Gender vs Loan Approval")
plt.savefig("visualizations/gender_approval.png")
plt.show()

# 3. Education vs Loan Approval

plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Education", hue="Loan_Status")
plt.title("Education vs Loan Approval")
plt.savefig("visualizations/education_approval.png")
plt.show()

# 4. Applicant Income Distribution

plt.figure(figsize=(7, 4))
sns.histplot(data=data, x="ApplicantIncome", kde=True)
plt.title("Applicant Income Distribution")
plt.savefig("visualizations/income_distribution.png")
plt.show()

# 5. Credit History vs Loan Approval

plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Credit_History", hue="Loan_Status")
plt.title("Credit History vs Loan Approval")
plt.savefig("visualizations/credit_history.png")
plt.show()

# 6. Property Area vs Loan Approval

plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Property_Area", hue="Loan_Status")
plt.title("Property Area vs Loan Approval")
plt.savefig("visualizations/property_area.png")
plt.show()

print("All EDA graphs generated successfully!")
