from src.preprocess import load_data
from src.train_model import train_model
from src.evaluate import evaluate
from src.extreme import detect_extreme
from src.sustainability import compute_score
from src.decision import decision_system
from src.digital_twin import simulate
from src.xai import explain
from src.visualize import plot_all
from src.geo_map import create_map

def main():
    print("🚀 INDUSTRY 5.0 CLIMATE AI SYSTEM")

    df = load_data()

    df = detect_extreme(df)

    df = compute_score(df)

    model, scaler, X, y = train_model(df)

    preds = evaluate(model, X, y)


    decision_system(df)

    simulate(model, df, "increase")
    simulate(model, df, "decrease")
    simulate(model, df, "industrial")

    explain(model, X)


    

    plot_all(y, preds, df)

    create_map()    

    print("\n✅ FULL ADVANCED SYSTEM COMPLETE")

if __name__ == "__main__":
    main()