import shap
import numpy as np
import matplotlib.pyplot as plt
import os

def explain(model, X):
    os.makedirs("outputs_graphs", exist_ok=True)

    seq = X.shape[1]
    feat = X.shape[2]

    X_flat = X.reshape((X.shape[0], -1))
    X_sample = X_flat[:50]

    def pred_fn(data):
        data = data.reshape((data.shape[0], seq, feat))
        return model.predict(data)

    explainer = shap.Explainer(pred_fn, X_sample, seed=42)
    shap_values = explainer(X_sample)

    shap.summary_plot(shap_values, X_sample, show=False)
    plt.savefig("outputs_graphs/shap.png")
    plt.close()