import pandas as pd
import numpy as np

def generate_quality_report(df: pd.DataFrame) -> dict:
    """
    Generates a high-level summary of data quality issues.
    This helps the user understand *why* we need preprocessing.
    """
    report = {}
    
    # 1. Check for Missing Values
    # df.isnull().sum() counts how many NaN (empty) values exist in each column.
    missing_counts = df.isnull().sum().to_dict()
    report["missing_values"] = missing_counts
    
    # 2. Check for Extreme Outliers (Values > 99th percentile)
    # We only care about numerical columns like 'daily_demand'
    if 'daily_demand' in df.columns:
        # Calculate the 99th percentile (a value higher than 99% of the data)
        p99 = df['daily_demand'].quantile(0.99)
        # Count how many rows have demand higher than this extreme threshold
        outlier_count = int((df['daily_demand'] > p99).sum())
        report["extreme_outliers"] = outlier_count
        report["p99_threshold"] = float(p99)
        
    return report

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the dataframe by handling missing values and capping outliers.
    Returns a clean, ready-to-use copy of the dataframe.
    """
    # Always operate on a copy so we don't accidentally modify the original raw data
    df_clean = df.copy()
    
    if 'daily_demand' not in df_clean.columns:
        return df_clean

    # -------------------------------------------------------------
    # STEP 1: Handle Missing Values (Imputation)
    # -------------------------------------------------------------
    # If a day's demand is missing, we shouldn't just delete the row (that breaks time-series).
    # Instead, we fill it with the "median" demand for that specific product at that hub.
    # We use median instead of mean because median is not affected by massive outliers.
    
    # Calculate the median demand grouped by Hub and Product
    medians = df_clean.groupby(['hub', 'product'])['daily_demand'].transform('median')
    
    # Fill missing values (NaN) with these calculated medians
    df_clean['daily_demand'] = df_clean['daily_demand'].fillna(medians)

    # -------------------------------------------------------------
    # STEP 2: Handle Outliers (IQR Capping)
    # -------------------------------------------------------------
    # Massive outliers (e.g., panic buying, data errors) ruin our forecast models.
    # We use the Interquartile Range (IQR) method to find and "cap" these values.
    
    # Find the 25th percentile (Q1) and 75th percentile (Q3)
    Q1 = df_clean['daily_demand'].quantile(0.25)
    Q3 = df_clean['daily_demand'].quantile(0.75)
    
    # IQR is the distance between Q3 and Q1
    IQR = Q3 - Q1
    
    # Define the upper bound. Anything above this is considered a crazy outlier.
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap the values: If a value is > upper_bound, set it to upper_bound.
    # We use np.where(condition, value_if_true, value_if_false)
    df_clean['daily_demand'] = np.where(
        df_clean['daily_demand'] > upper_bound, 
        upper_bound, 
        df_clean['daily_demand']
    )
    
    return df_clean
