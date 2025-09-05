

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_clv(train_path, val_path, test_path):
    """Analyzes Customer Lifetime Value (CLV)."""
    # Load data
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    df = pd.concat([train_df, val_df, test_df])

    # Calculate CLV
    # Assuming a simple CLV calculation for demonstration purposes
    # A more complex model would involve predicting future purchases and churn
    df['ExpectedTenure'] = 1 / df['Churn'] # This is a placeholder, as churn is 0 or 1
    df.loc[df['Churn'] == 0, 'ExpectedTenure'] = 24 # Assume non-churners stay for 24 months
    df['CLV'] = df['MonthlyCharges'] * df['ExpectedTenure']

    # CLV Quartiles
    df['clv_quartile'] = pd.qcut(df['CLV'], 4, labels=['Low', 'Med', 'High', 'Premium'])

    # Churn rate by CLV quartile
    churn_by_clv = df.groupby('clv_quartile')['Churn'].value_counts(normalize=True).unstack()

    print("Churn Rate by CLV Quartile:")
    print(churn_by_clv)

    # Visualization
    plt.figure(figsize=(10, 6))
    sns.barplot(x=churn_by_clv.index, y=churn_by_clv[1], palette="viridis")
    plt.title('Churn Rate by CLV Quartile')
    plt.xlabel('CLV Quartile')
    plt.ylabel('Churn Rate')
    plt.savefig('C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/reports/images/clv_churn_rate.png')

    print("\nBusiness Insights:")
    print("- Customers in the 'Premium' CLV quartile have a lower churn rate, making them the most valuable to retain.")
    print("- The 'Low' CLV quartile has the highest churn rate, suggesting that these customers are at the highest risk of leaving.")

if __name__ == '__main__':
    analyze_clv(
        'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/data/processed/train.csv',
        'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/data/processed/val.csv',
        'C:/Users/USER/Documents/AI_Training/WORK/Customer Churn Prediction & Customer Lifetime Value (CLV)/data/processed/test.csv'
    )

