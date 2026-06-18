import numpy as np
from sklearn.preprocessing import MinMaxScaler

SEQ_LENGTH = 10

def simulate(model, df, scenario="increase"):
    print(f"🌍 Digital Twin Scenario: {scenario}")

    df_sim = df.copy()

    if scenario == "increase":
        df_sim['pm2.5'] += 10
    elif scenario == "decrease":
        df_sim['pm2.5'] -= 10
    elif scenario == "industrial":
        df_sim['co'] += 5

    scaler = MinMaxScaler()
    data = scaler.fit_transform(df_sim.values)

    X = []
    for i in range(len(data)-SEQ_LENGTH):
        X.append(data[i:i+SEQ_LENGTH])

    X = np.array(X)

    preds = model.predict(X)

    print("Predictions:", preds[:5])