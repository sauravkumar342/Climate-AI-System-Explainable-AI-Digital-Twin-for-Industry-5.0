import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from src.transformer_model import transformer_model
from tensorflow.keras.layers import Input, LSTM, Dense, Conv1D, MaxPooling1D, Attention, Flatten

SEQ_LENGTH = 10

def create_sequences(data):
    X, y = [], []
    for i in range(len(data)-SEQ_LENGTH):
        X.append(data[i:i+SEQ_LENGTH])
        y.append(data[i+SEQ_LENGTH][0])
    return np.array(X), np.array(y)

def train_model(df):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df.values)

    X, y = create_sequences(data_scaled)

    split = int(len(X)*0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    inp = Input(shape=(X.shape[1], X.shape[2]))

    x = Conv1D(32, 2, activation='relu')(inp)
    x = MaxPooling1D()(x)

    lstm_out = LSTM(64, return_sequences=True)(x)

    attn = Attention()([lstm_out, lstm_out])
    flat = Flatten()(attn)

    x = Dense(128, activation='relu')(flat)
    out = Dense(1)(x)

    model = Model(inputs=inp, outputs=out)

    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=10)

    model = transformer_model((X.shape[1], X.shape[2]))
    model.fit(X_train, y_train, epochs=30)

    return model, scaler, X_test, y_test