# Customer Churn Prediction

Predicts whether a telecom customer will churn (leave) based on their account details, contract type, and services used.

## Results
- Logistic Regression: 73.9% accuracy, 0.613 F1-score
- Random Forest: 77.6% accuracy, 0.609 F1-score
- Top churn drivers: Total Charges, Tenure, Monthly Charges, Contract Type

## Tech stack
Python, Pandas, Scikit-learn, NumPy

## How to run
pip install pandas numpy scikit-learn matplotlib seaborn
python churn_prediction.py

## Dataset
IBM Telco Customer Churn dataset (7,043 customers, 21 features)