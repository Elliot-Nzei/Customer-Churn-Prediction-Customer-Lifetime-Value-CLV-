import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from src.data_prep import create_features

# --- Caching Functions ---

@st.cache_data
def load_processed_data():
    """Loads the processed train, validation, and test sets."""
    train_df = pd.read_csv('data/processed/train.csv')
    val_df = pd.read_csv('data/processed/val.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    return train_df, val_df, test_df

@st.cache_resource
def load_assets():
    """Loads all models and the preprocessor."""
    assets = {
        'Logistic Regression': joblib.load('models/logistic.pkl'),
        'Random Forest': joblib.load('models/rf.pkl'),
        'XGBoost': joblib.load('models/xgb.pkl'),
        'preprocessor': joblib.load('models/preprocessor.pkl')
    }
    return assets

@st.cache_data
def load_metrics():
    """Loads model performance metrics."""
    return pd.read_csv('reports/model_performance_metrics.csv')

# --- Load Assets ---

assets = {
    'Logistic Regression': joblib.load('models/logistic.pkl'),
    'Random Forest': joblib.load('models/rf.pkl'),
    'XGBoost': joblib.load('models/xgb.pkl'),
    'preprocessor': joblib.load('models/preprocessor.pkl')
}
preprocessor = assets['preprocessor']
models = {k: v for k, v in assets.items() if k != 'preprocessor'}
train_df, val_df, test_df = load_processed_data()

# --- App Structure ---

st.title('Customer Churn Prediction & CLV')
tabs = st.tabs(["Predict", "Model Performance", "CLV Overview"])

# --- Predict Tab ---
with tabs[0]:
    st.header("Predict Customer Churn")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox('Gender', ['Male', 'Female'])
            senior_citizen = st.selectbox('Senior Citizen', ['No', 'Yes'])
            partner = st.selectbox('Partner', ['No', 'Yes'])
            dependents = st.selectbox('Dependents', ['No', 'Yes'])
            phone_service = st.selectbox('Phone Service', ['No', 'Yes'])
            multiple_lines = st.selectbox('Multiple Lines', ['No phone service', 'No', 'Yes'])
        with col2:
            internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
            online_security = st.selectbox('Online Security', ['No internet service', 'No', 'Yes'])
            online_backup = st.selectbox('Online Backup', ['No internet service', 'No', 'Yes'])
            device_protection = st.selectbox('Device Protection', ['No internet service', 'No', 'Yes'])
            tech_support = st.selectbox('Tech Support', ['No internet service', 'No', 'Yes'])
            streaming_tv = st.selectbox('Streaming TV', ['No internet service', 'No', 'Yes'])
        with col3:
            streaming_movies = st.selectbox('Streaming Movies', ['No internet service', 'No', 'Yes'])
            contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
            paperless_billing = st.selectbox('Paperless Billing', ['No', 'Yes'])
            payment_method = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
            monthly_charges = st.number_input('Monthly Charges', min_value=0.0, max_value=200.0, value=70.0)
            total_charges = st.number_input('Total Charges', min_value=0.0, max_value=10000.0, value=1400.0)
            tenure = st.slider("Tenure (months)", 0, 72, 24)

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        input_data = pd.DataFrame({
            'customerID': ['new_customer'], # Dummy ID
            'gender': [gender], 'SeniorCitizen': [senior_citizen], 'Partner': [partner],
            'Dependents': [dependents], 'tenure': [tenure], 'PhoneService': [phone_service],
            'MultipleLines': [multiple_lines], 'InternetService': [internet_service],
            'OnlineSecurity': [online_security], 'OnlineBackup': [online_backup],
            'DeviceProtection': [device_protection], 'TechSupport': [tech_support],
            'StreamingTV': [streaming_tv], 'StreamingMovies': [streaming_movies],
            'Contract': [contract], 'PaperlessBilling': [paperless_billing],
            'PaymentMethod': [payment_method], 'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges]
        })

        input_features = create_features(input_data)
        processed_input_np = preprocessor.transform(input_features)
        
        model_choice = st.session_state.get('model_choice', 'Logistic Regression')
        selected_model = models[model_choice]

        # --- ADD THIS LINE ---
        churn_probability = selected_model.predict_proba(processed_input_np)[:, 1][0]

        st.subheader("Churn Prediction Result")
        
        # Determine risk level and color
        if churn_probability < 0.3:
            risk_level = "Low Risk"
            risk_color = "green"
        elif churn_probability < 0.6:
            risk_level = "Medium Risk"
            risk_color = "orange"
        else:
            risk_level = "High Risk"
            risk_color = "red"

        st.markdown(f"<h3 style=\"color:{risk_color};\">{risk_level}</h3>", unsafe_allow_html=True)
        st.metric("Churn Probability", f"{churn_probability*100:.2f}%")
        st.progress(churn_probability)

        st.write(f"**Interpretation:** This customer has a **{risk_level}** of churning. "
                 f"A probability of {churn_probability*100:.2f}% suggests {{'they are unlikely to leave.' if churn_probability < 0.3 else 'they might be considering leaving.' if churn_probability < 0.6 else 'they are highly likely to churn. Immediate action may be required.'}}")

        expected_tenure = 24
        clv = monthly_charges * expected_tenure
        st.write(f"Estimated CLV: **${clv:.2f}** (based on Monthly Charges * {expected_tenure} months expected tenure)")

# --- Model Performance Tab ---
with tabs[1]:
    st.header("Model Performance")

    # --- Create sub-tabs ---
    perf_tabs = st.tabs(["Metrics Comparison", "Interactive Analysis", "Feature Importance"])

    # --- Tab 1: Metrics Comparison ---
    with perf_tabs[0]:
        st.subheader("Overall Model Comparison")
        
        # Metrics Table
        metrics_df = load_metrics()
        styled_metrics = metrics_df.style.highlight_max(subset=["Precision", "Recall", "F1 Score", "AUC-ROC"], color='lightgreen').format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1 Score": "{:.4f}", "AUC-ROC": "{:.4f}"})
        st.dataframe(styled_metrics)

        st.write("---")
        
        X_test = test_df.drop(columns=['Churn', 'customerID'], errors='ignore')
        y_test = test_df['Churn'].map({'No': 0, 'Yes': 1})

        col1, col2 = st.columns(2)
        
        # ROC Curves
        with col1:
            fig_roc, ax_roc = plt.subplots()
            for name, model in models.items():
                y_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                ax_roc.plot(fpr, tpr, label=name)
            ax_roc.plot([0, 1], [0, 1], 'k--', label='Random')
            ax_roc.set_xlabel('False Positive Rate')
            ax_roc.set_ylabel('True Positive Rate')
            ax_roc.set_title('ROC Curves')
            ax_roc.legend()
            st.pyplot(fig_roc)

        # Precision-Recall Curves
        with col2:
            fig_pr, ax_pr = plt.subplots()
            for name, model in models.items():
                y_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_proba)
                ax_pr.plot(recall, precision, label=name)
            ax_pr.set_xlabel('Recall')
            ax_pr.set_ylabel('Precision')
            ax_pr.set_title('Precision-Recall Curves')
            ax_pr.legend()
            st.pyplot(fig_pr)

    # --- Tab 2: Interactive Analysis ---
    with perf_tabs[1]:
        st.subheader("Interactive Threshold Analysis")
        model_choice_interactive = st.selectbox("Choose a model for interactive analysis", list(models.keys()))
        
        threshold = st.slider("Classification Threshold", 0.0, 1.0, 0.5, 0.01, key='interactive_slider')

        selected_model = models[model_choice_interactive]
        y_proba = selected_model.predict_proba(X_test)[:, 1]
        y_pred_interactive = (y_proba >= threshold).astype(int)
        
        cm = confusion_matrix(y_test, y_pred_interactive)
        
        fig_cm, ax_cm = plt.subplots()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[False, True])
        disp.plot(cmap=plt.cm.Blues, ax=ax_cm)
        ax_cm.set_title(f'Confusion Matrix for {model_choice_interactive} at threshold {threshold:.2f}')
        st.pyplot(fig_cm)

    # --- Tab 3: Feature Importance ---
    with perf_tabs[2]:
        st.subheader("Feature Importance")
        model_choice_importance = st.selectbox("Choose a model to see its feature importances", list(models.keys()))

        if model_choice_importance == 'Logistic Regression':
            lr_model = models['Logistic Regression']
            try:
                cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out()
                num_feature_names = preprocessor.transformers_[0][2]
                all_feature_names = list(num_feature_names) + list(cat_feature_names) + ['internet_but_no_tech_support']
            except Exception:
                all_feature_names = list(X_test.columns)

            try:
                importance = pd.DataFrame({
                    'feature': all_feature_names,
                    'importance': np.abs(lr_model.coef_[0])
                }).sort_values('importance', ascending=False)
                
                fig_imp, ax_imp = plt.subplots(figsize=(10, 8))
                sns.barplot(x='importance', y='feature', data=importance.head(20), ax=ax_imp)
                ax_imp.set_title('Logistic Regression Feature Importance')
                st.pyplot(fig_imp)
            except Exception as e:
                st.warning(f"Could not generate feature importance plot for Logistic Regression. Error: {e}")
        else:
            st.image(f'reports/images/{model_choice_importance.lower().replace(" ", "_")}_shap_summary.png')


# --- CLV Overview Tab ---
with tabs[2]:
    st.header("Customer Lifetime Value (CLV) Overview")
    st.write("This section provides insights into Customer Lifetime Value (CLV) and its relationship with churn.")

    clv_df = pd.read_csv('data/raw/Telco-Customer-Churn.csv') # Load raw for simple CLV demo
    clv_df['TotalCharges'] = pd.to_numeric(clv_df['TotalCharges'], errors='coerce').fillna(0)
    clv_df['Churn'] = clv_df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

    clv_df['ExpectedTenure'] = 24 # Assumption for simplified CLV calculation
    clv_df['CLV'] = clv_df['MonthlyCharges'] * clv_df['ExpectedTenure']
    clv_df['clv_quartile'] = pd.qcut(clv_df['CLV'], 4, labels=['Low', 'Medium', 'High', 'Premium'])

    st.subheader("CLV Distribution by Churn Status")
    fig_clv_dist, ax_clv_dist = plt.subplots(figsize=(10, 6))
    sns.violinplot(x='Churn', y='CLV', data=clv_df, ax=ax_clv_dist, palette={'0': 'skyblue', '1': 'salmon'})
    ax_clv_dist.set_title('CLV Distribution for Churned vs. Non-Churned Customers')
    ax_clv_dist.set_xlabel('Churn (0 = No, 1 = Yes)')
    ax_clv_dist.set_ylabel('Customer Lifetime Value')
    st.pyplot(fig_clv_dist)

    st.subheader("Churn Rate by CLV Quartile")
    churn_by_clv = clv_df.groupby('clv_quartile', observed=True)['Churn'].value_counts(normalize=True).unstack().fillna(0)
    churn_by_clv['Churn_Rate'] = churn_by_clv[1] # Churn rate is the proportion of 'Yes'

    fig_churn_clv, ax_churn_clv = plt.subplots(figsize=(10, 6))
    sns.barplot(x=churn_by_clv.index, y=churn_by_clv['Churn_Rate'], palette="viridis", ax=ax_churn_clv)
    ax_churn_clv.set_title('Churn Rate by CLV Quartile')
    ax_churn_clv.set_xlabel('CLV Quartile')
    ax_churn_clv.set_ylabel('Churn Rate')
    
    # Add percentage labels on top of bars
    for container in ax_churn_clv.containers:
        ax_churn_clv.bar_label(container, fmt='%.1%%')
    
    st.pyplot(fig_churn_clv)

    st.subheader("Key CLV Insights")
    st.write("""
    - **Higher CLV, Lower Churn:** Generally, customers with higher estimated Customer Lifetime Value (CLV) tend to have lower churn rates. This suggests that more valuable customers are more loyal.
    - **Targeted Retention:** Retention efforts should be strategically focused on high-CLV customers, as preventing their churn will have a greater impact on overall revenue.
    - **Risk in Low CLV:** Customers in the 'Low' CLV quartile often exhibit the highest churn rates, indicating they might require different engagement strategies or may not be worth extensive retention efforts.
    - **Simplified CLV Model:** Please note that the CLV calculation used here (`MonthlyCharges * ExpectedTenure`) is a simplified model for demonstration. A more sophisticated CLV model would incorporate factors like customer acquisition cost, discounting future revenues, and more complex behavioral patterns.
    """)