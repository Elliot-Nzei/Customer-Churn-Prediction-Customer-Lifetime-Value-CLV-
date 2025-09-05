import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluates a given model and returns a dictionary of metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, y_proba)
    }
    
    print(f"{model_name} Metrics:")
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"  {metric}: {value:.4f}")
            
    return metrics

def train_models(train_path, val_path, test_path, models_dir='models', reports_dir='reports'):
    """Trains models, evaluates them, and saves models and metrics."""
    # Load data
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    # Map target variable to numeric
    train_df['Churn'] = train_df['Churn'].map({'No': 0, 'Yes': 1})
    val_df['Churn'] = val_df['Churn'].map({'No': 0, 'Yes': 1})
    test_df['Churn'] = test_df['Churn'].map({'No': 0, 'Yes': 1})

    # Prepare data: Combine train and validation sets for final training
    X_train = train_df.drop(['Churn', 'customerID'], axis=1)
    y_train = train_df['Churn']
    X_val = val_df.drop(['Churn', 'customerID'], axis=1)
    y_val = val_df['Churn']
    
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    X_test = test_df.drop(['Churn', 'customerID'], axis=1)
    y_test = test_df['Churn']

    all_metrics = []

    # Ensure output directories exist
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # Logistic Regression
    print("\n--- Training Logistic Regression ---")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_full, y_train_full)
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    all_metrics.append(lr_metrics)
    joblib.dump(lr_model, os.path.join(models_dir, 'logistic.pkl'))

    # Random Forest
    print("\n--- Training Random Forest ---")
    rf_model = RandomForestClassifier(random_state=42, max_depth=10, min_samples_leaf=5)
    rf_model.fit(X_train_full, y_train_full)
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    all_metrics.append(rf_metrics)
    joblib.dump(rf_model, os.path.join(models_dir, 'rf.pkl'))

    # XGBoost
    print("\n--- Training XGBoost ---")
    xgb_model = XGBClassifier(random_state=42, max_depth=5, learning_rate=0.1, use_label_encoder=False, eval_metric='logloss')
    xgb_model.fit(X_train_full, y_train_full)
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    all_metrics.append(xgb_metrics)
    joblib.dump(xgb_model, os.path.join(models_dir, 'xgb.pkl'))

    # Save metrics to CSV
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = os.path.join(reports_dir, 'model_performance_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nPerformance metrics saved to {metrics_path}")


if __name__ == '__main__':
    train_models(
        'data/processed/train.csv',
        'data/processed/val.csv',
        'data/processed/test.csv'
    )
