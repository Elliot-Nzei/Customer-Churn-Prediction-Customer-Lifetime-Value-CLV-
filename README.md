# Customer Churn Prediction & Customer Lifetime Value (CLV)

## Project Overview
This project aims to predict customer churn for a SaaS company and estimate Customer Lifetime Value (CLV) to identify valuable customers for retention. The solution includes data preparation, CLV analysis, machine learning model training (Logistic Regression, Random Forest, XGBoost), model interpretability using SHAP, and an interactive Streamlit web application for predictions and insights.

## Business Context
SaaS companies face significant revenue loss due to customer churn. By predicting who is likely to churn and understanding the lifetime value of customers, businesses can prioritize retention efforts and optimize their strategies to maximize revenue.

## CLV Assumptions
For this project, CLV is calculated as: `CLV = MonthlyCharges × ExpectedTenure (months)`. We assume an `ExpectedTenure` of 24 months for non-churning customers. This is a simplified model for demonstration purposes; a real-world CLV model would involve more complex factors like discount rates, cost of service, and predicted future purchases.

## How to Run the Application

### 1. Clone the Repository
```bash
git clone <your-github-repo-url>
cd customer-churn-prediction
```

### 2. Set up Virtual Environment (Recommended)
```bash
python -m venv venv
.\venv\Scripts\activate  # On Windows
source venv/bin/activate  # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Data Preparation
Ensure the `Telco-Customer-Churn.csv` dataset is placed in the `data/raw/` directory. You can download it from: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`.

Then, run the data preparation script:
```bash
python src/data_prep.py
```
This will process the raw data and save the train, validation, and test sets to `data/processed/`.

### 5. CLV Analysis
Run the CLV analysis script:
```bash
python src/clv_analysis.py
```
This will perform CLV calculations, segment customers, and generate insights and plots.

### 6. Train Models
Run the model training script:
```bash
python src/train_models.py
```
This will train Logistic Regression, Random Forest, and XGBoost models and save them to the `models/` directory.

### 7. Run Interpretability Analysis
Run the interpretability script:
```bash
python src/interpretability.py
```
This will generate feature importance and SHAP explanations for the trained models.

### 8. Run the Streamlit App
```bash
streamlit run app.py
```
This will launch the interactive web application in your browser.

## Project Structure
```
project2-churn-prediction/
├── README.md
├── AI_USAGE.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data_prep.py
│   ├── clv_analysis.py
│   ├── train_models.py
│   ├── interpretability.py
│   └── predict.py (Not implemented in this project, but good practice)
├── models/
│   ├── logistic.pkl
│   ├── rf.pkl
│   └── xgb.pkl
├── app.py
└── notebooks/
    └── exploration.ipynb (optional)
```

## Public App URL
[Link to your deployed Streamlit app (to be added after deployment)]

## Video Demo
[Link to your 2-3 minute video demo (to be added after recording)]
