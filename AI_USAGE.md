# AI Usage Documentation

This document outlines how AI assistance was used in the development of the Customer Churn Prediction project.

## Summary of AI Assistance

AI was used as a coding assistant for generating boilerplate code, debugging, and explaining concepts.

## Key Interactions

### 1. Initial Project Setup
- **Prompt:** "Generate a Python script to prepare the Telco Churn dataset. It should handle missing values in 'TotalCharges', create features like 'tenure_bucket' and 'services_count', encode categorical variables, and split the data into 60/20/20 stratified train/val/test sets."
- **AI's Contribution:** Generated the initial `src/data_prep.py` script.
- **Verification:** The generated code was reviewed to verify the feature engineering logic and to ensure the data split was correctly stratified by the 'Churn' column.

### 2. Model Training
- **Prompt:** "Write a Python script to train and evaluate Logistic Regression, Random Forest, and XGBoost models on the preprocessed churn data. Tune 2-3 important hyperparameters for the tree-based models and save the trained models to disk."
- **AI's Contribution:** Provided the `src/train_models.py` script with training loops and evaluation metrics.
- **Verification:** The hyperparameter tuning ranges were adjusted, and model serialization with `joblib` was confirmed. Evaluation metrics (Precision, Recall, F1, AUC) were verified for correctness on the test set.

### 3. Streamlit App Development
- **Prompt:** "Create a multi-tab Streamlit application. The first tab should have a form for user input to predict churn. The second tab should show model performance metrics and ROC curves. The third tab should display CLV analysis results."
- **AI's Contribution:** Generated the structure of `app.py` with all the required tabs and placeholder widgets.
- **Verification:** UI widgets were connected to the model prediction logic, SHAP and confusion matrix plots were implemented, and hardcoded file paths were refactored to use relative paths for portability.

### 4. Debugging
- **Prompt:** "My Streamlit app is slow to load. How can I improve its performance?"
- **AI's Contribution:** Suggested using `@st.cache_data` for loading data and `@st.cache_resource` for loading models and SHAP explainers.
- **Verification:** The caching decorators were implemented as suggested, resulting in a significant improvement in application load times.
