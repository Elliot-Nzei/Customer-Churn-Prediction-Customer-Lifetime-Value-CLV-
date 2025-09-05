import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

def create_features(df):
    """Creates new features for the Telco dataset."""
    df_copy = df.copy()
    # Handle missing values in TotalCharges
    df_copy['TotalCharges'] = pd.to_numeric(df_copy['TotalCharges'], errors='coerce')
    median_total_charges = df_copy['TotalCharges'].median()
    df_copy['TotalCharges'].fillna(median_total_charges, inplace=True)

    # Feature Engineering
    df_copy['tenure_bucket'] = pd.cut(df_copy['tenure'], bins=[0, 6, 12, 24, 73], labels=['0-6m', '6-12m', '12-24m', '24m+'], right=False)

    service_columns = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                       'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    for col in service_columns:
        if 'Yes' in df_copy[col].unique():
             df_copy[col+'_bool'] = df_copy[col].apply(lambda x: 1 if x == 'Yes' else 0)
    
    df_copy['services_count'] = df_copy[[col+'_bool' for col in service_columns if col+'_bool' in df_copy.columns]].sum(axis=1)

    for col in service_columns:
        if col+'_bool' in df_copy.columns:
            df_copy.drop(col+'_bool', axis=1, inplace=True)

    df_copy['monthly_to_total_ratio'] = df_copy['TotalCharges'] / df_copy.apply(lambda row: max(1, row['tenure'] * row['MonthlyCharges']), axis=1)
    df_copy['monthly_to_total_ratio'].fillna(0, inplace=True)

    df_copy['internet_but_no_tech_support'] = ((df_copy['InternetService'] != 'No') & (df_copy['TechSupport'] == 'No')).astype(int)
    
    df_copy['SeniorCitizen'] = df_copy['SeniorCitizen'].map({0: 'No', 1: 'Yes'})

    return df_copy

def main():
    """Main data preparation script."""
    
    RAW_DATA_PATH = 'data/raw/Telco-Customer-Churn.csv'
    PROCESSED_DIR = 'data/processed'
    MODELS_DIR = 'models'
    PREPROCESSOR_PATH = os.path.join(MODELS_DIR, 'preprocessor.pkl')

    df = pd.read_csv(RAW_DATA_PATH)
    df = create_features(df)

    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42, stratify=y_train)

    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if 'internet_but_no_tech_support' in numeric_features:
        numeric_features.remove('internet_but_no_tech_support')

    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    if 'customerID' in categorical_features:
        categorical_features.remove('customerID')

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('passthrough_binary', 'passthrough', ['internet_but_no_tech_support'])
        ],
        remainder='drop'
    )

    print("Fitting preprocessor on training data...")
    preprocessor.fit(X_train)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"Preprocessor saved to {PREPROCESSOR_PATH}")

    print("Transforming data...")
    
    try:
        cat_cols_transformed = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    except AttributeError:
        cat_cols_transformed = preprocessor.named_transformers_['cat'].get_feature_names(categorical_features)
        
    all_cols_transformed = numeric_features + list(cat_cols_transformed) + ['internet_but_no_tech_support']

    def transform_and_save(X, y, name):
        X_processed = preprocessor.transform(X)
        df_processed = pd.DataFrame(X_processed, columns=all_cols_transformed, index=X.index)
        df_processed['Churn'] = y.values
        df_processed['customerID'] = X['customerID'].values
        
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        path = os.path.join(PROCESSED_DIR, f'{name}.csv')
        df_processed.to_csv(path, index=False)
        print(f"Saved {name} set to {path}")

    transform_and_save(X_train, y_train, 'train')
    transform_and_save(X_val, y_val, 'val')
    transform_and_save(X_test, y_test, 'test')

    print(f"Data preparation complete. Processed files saved to {PROCESSED_DIR}")

if __name__ == '__main__':
    main()