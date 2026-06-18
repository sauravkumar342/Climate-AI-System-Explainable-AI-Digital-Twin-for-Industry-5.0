from sklearn.ensemble import IsolationForest

def detect_extreme(df):
    model = IsolationForest(contamination=0.01, random_state=42)
    df['extreme'] = model.fit_predict(df)

    print("🔥 Extreme Events:", (df['extreme'] == -1).sum())

    return df