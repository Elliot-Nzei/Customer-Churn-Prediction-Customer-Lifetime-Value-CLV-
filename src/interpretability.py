import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

def logistic_regression_importance(model_path, train_path):
    """Calculates and displays feature importance for Logistic Regression."""
    model = joblib.load(model_path)
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(['Churn', 'customerID'], axis=1)

    # Calculate feature importance
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': np.abs(model.coef_[0]) * X_train.std()
    }).sort_values('importance', ascending=False)

    print("Logistic Regression Feature Importance:")
    print(importance)
    return importance

def shap_explanation(model_path, X_data, model_name):
    """Generates and displays SHAP explanations for tree-based models."""
    model = joblib.load(model_path)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_data)

    print(f"\n--- SHAP Explanation for {model_name} ---")
    # Global explanation (summary plot)
    shap.summary_plot(shap_values, X_data, show=False)
    plt.title(f"SHAP Summary Plot for {model_name}")
    plt.savefig(f'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/reports/images/{model_name.lower().replace(" ", "_")}_shap_summary.png')
    plt.clf() # Clear the current figure

    # Local explanation (for a single instance, e.g., first row)
    shap.initjs()
    # shap.force_plot(explainer.expected_value, shap_values[0,:], X_data.iloc[0,:], show=False)
    # plt.savefig(f'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/{model_name.lower().replace(" ", "_")}_shap_force.png')
    # plt.clf() # Clear the current figure

def run_interpretability(train_path, model_dir):
    """Runs interpretability analysis for all trained models."""
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(['Churn', 'customerID'], axis=1)

    # Logistic Regression
    lr_importance = logistic_regression_importance(f'{model_dir}/logistic.pkl', train_path)

    # Random Forest
    shap_explanation(f'{model_dir}/rf.pkl', X_train, "Random Forest")

    # XGBoost
    shap_explanation(f'{model_dir}/xgb.pkl', X_train, "XGBoost")

if __name__ == '__main__':
    run_interpretability(
        'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/data/processed/train.csv',
        'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/models'
    )