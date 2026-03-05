import pandas as pd


def run_eda():
    print("===== Running EDA =====")

    # Load dataset
    df = pd.read_csv("data/fitbit_data.csv")

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())