from sklearn.preprocessing import MinMaxScaler

def compute_score(df):
    print("🌱 Calculating Sustainability Score...")

    score = (
        0.4 * df['pm2.5'] +
        0.2 * df['no2'] +
        0.1 * df['co'] +
        0.1 * df['so2'] +
        0.2 * df['o3']
    )

    scaler = MinMaxScaler()
    df['sustainability_score'] = scaler.fit_transform(score.values.reshape(-1,1))

    return df