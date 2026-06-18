import matplotlib.pyplot as plt
import os

def plot_all(y, preds, df):
    os.makedirs("outputs_graphs", exist_ok=True)

    # Prediction graph
    plt.figure()
    plt.plot(y, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.legend()
    plt.savefig("outputs_graphs/prediction.png")
    plt.close()

    # Sustainability graph
    plt.figure()
    plt.plot(df['sustainability_score'])
    plt.title("Sustainability Score")
    plt.savefig("outputs_graphs/sustainability.png")
    plt.close()


    # Prediction
    plt.figure()
    plt.plot(y, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.legend()
    plt.savefig("outputs_graphs/prediction.png")
    plt.close()

    # Sustainability
    plt.figure()
    plt.plot(df['sustainability_score'])
    plt.title("Sustainability Index")
    plt.savefig("outputs_graphs/sustainability.png")
    plt.close()

    # Extreme events
    plt.figure()
    plt.plot(df['extreme'])
    plt.title("Extreme Events")
    plt.savefig("outputs_graphs/extreme.png")
    plt.close()