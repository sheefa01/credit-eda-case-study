import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Starting Credit EDA Case Study...")
    
    # 1. Load Data
    # Assuming datasets are downloaded and placed in the same directory
    app_data_path = 'application_data.csv'
    prev_app_data_path = 'previous_application.csv'
    
    if not os.path.exists(app_data_path) or not os.path.exists(prev_app_data_path):
        print(f"Error: Datasets not found in {os.getcwd()}.")
        print("Please download application_data.csv and previous_application.csv from:")
        print("https://www.kaggle.com/code/skagrawal/credit-eda-case-study/input")
        return
        
    print("Loading datasets...")
    df_app = pd.read_csv(app_data_path)
    df_prev = pd.read_csv(prev_app_data_path)
    
    # Create an Excel writer object for our analytics output
    excel_file = 'Credit_EDA_Analytics.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    
    # 2. Data Cleaning & Preparation
    print("Cleaning data...")
    # Calculate percentage of missing values
    missing_app = pd.DataFrame((df_app.isnull().sum() / len(df_app)) * 100, columns=['Missing_Percentage'])
    missing_app = missing_app[missing_app['Missing_Percentage'] > 0].sort_values(by='Missing_Percentage', ascending=False)
    
    # Write missing values info to Excel
    missing_app.to_excel(writer, sheet_name='Missing_Values')
    
    # Impute or drop columns with too many missing values (>50%)
    cols_to_drop = missing_app[missing_app['Missing_Percentage'] > 50].index
    df_app_cleaned = df_app.drop(columns=cols_to_drop)
    
    # 3. Analyze TARGET Variable (Data Imbalance)
    print("Analyzing Target Variable...")
    target_dist = df_app_cleaned['TARGET'].value_counts(normalize=True) * 100
    target_df = pd.DataFrame(target_dist).rename(columns={'TARGET': 'Percentage'})
    target_df.to_excel(writer, sheet_name='Target_Imbalance')
    
    # 4. Univariate & Bivariate Analysis
    print("Performing Univariate & Bivariate Analysis...")
    
    # Analyze Income Type vs Target
    income_target = df_app_cleaned.groupby('NAME_INCOME_TYPE')['TARGET'].mean().sort_values(ascending=False) * 100
    income_target_df = pd.DataFrame(income_target).rename(columns={'TARGET': 'Default_Rate_Percentage'})
    income_target_df.to_excel(writer, sheet_name='Income_Type_Default_Rate')
    
    # Analyze Education Type vs Target
    edu_target = df_app_cleaned.groupby('NAME_EDUCATION_TYPE')['TARGET'].mean().sort_values(ascending=False) * 100
    edu_target_df = pd.DataFrame(edu_target).rename(columns={'TARGET': 'Default_Rate_Percentage'})
    edu_target_df.to_excel(writer, sheet_name='Education_Default_Rate')
    
    # 5. Correlation Analysis
    print("Performing Correlation Analysis...")
    # Select numeric columns for correlation
    numeric_cols = df_app_cleaned.select_dtypes(include=[np.number]).columns
    # To avoid huge correlation matrix, we'll pick top correlated features with TARGET
    corr_with_target = df_app_cleaned[numeric_cols].corr()['TARGET'].sort_values(ascending=False)
    
    top_positive_corr = corr_with_target.head(10)
    top_negative_corr = corr_with_target.tail(10)
    
    corr_df = pd.concat([top_positive_corr, top_negative_corr])
    corr_df = pd.DataFrame(corr_df).rename(columns={'TARGET': 'Correlation_with_TARGET'})
    corr_df.to_excel(writer, sheet_name='Top_Correlations')
    
    # 6. Merge with Previous Application Data
    print("Analyzing Previous Applications...")
    # Merge on SK_ID_CURR
    merged_df = pd.merge(df_app_cleaned[['SK_ID_CURR', 'TARGET']], df_prev, on='SK_ID_CURR', how='inner')
    
    # Analyze Contract Status in previous applications vs Current Target
    prev_status_target = merged_df.groupby('NAME_CONTRACT_STATUS')['TARGET'].mean().sort_values(ascending=False) * 100
    prev_status_target_df = pd.DataFrame(prev_status_target).rename(columns={'TARGET': 'Current_Default_Rate_Percentage'})
    prev_status_target_df.to_excel(writer, sheet_name='Prev_Status_vs_Current_Default')
    
    # Save Excel file
    writer.close()
    print(f"Analytics successfully saved to {excel_file}")
    
    # Generate some plots (Analytics)
    print("Generating plots...")
    os.makedirs('plots', exist_ok=True)
    
    # Plot Target Imbalance
    plt.figure(figsize=(8, 6))
    sns.countplot(data=df_app_cleaned, x='TARGET')
    plt.title('Target Variable Distribution (0: Repaid, 1: Default)')
    plt.savefig('plots/target_distribution.png')
    plt.close()
    
    # Plot Income Type vs Default Rate
    plt.figure(figsize=(12, 6))
    sns.barplot(x=income_target.index, y=income_target.values)
    plt.title('Default Rate by Income Type')
    plt.xticks(rotation=45)
    plt.ylabel('Default Rate (%)')
    plt.tight_layout()
    plt.savefig('plots/income_type_default_rate.png')
    plt.close()
    
    print("Plots saved in 'plots' directory.")
    print("EDA completely successfully!")

if __name__ == "__main__":
    main()
