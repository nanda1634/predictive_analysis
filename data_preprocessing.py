import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    df['VisitDate'] = pd.to_datetime(df['VisitDate'])
    df['DayOfWeek'] = df['VisitDate'].dt.day_name()

    # Create target column: purchase on next visit
    df['PurchaseNext'] = df.groupby('CustomerID')['Purchased'].shift(-1)

    # Drop missing target values
    df = df.dropna(subset=['PurchaseNext'])

    return df
