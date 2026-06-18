import pandas as pd

def load_data():
    df = pd.read_csv("data/dataset.csv")
    df.columns = df.columns.str.strip().str.lower()

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna()

    df = df[['pm2.5','pm10','no2','co','so2','o3']]

    df = df.ffill().bfill()

    print("✅ Data Loaded:", df.shape)

    return df.reset_index(drop=True)