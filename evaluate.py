from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def evaluate(model, X, y):
    preds = model.predict(X)

    mse = mean_squared_error(y, preds)
    mae = mean_absolute_error(y, preds)

    print("MSE:", mse)
    print("MAE:", mae)

    return preds