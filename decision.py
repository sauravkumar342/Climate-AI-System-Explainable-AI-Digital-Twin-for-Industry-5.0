def decision_system(df):
    print("🧠 Running Decision System...")

    decisions = []

    for val in df['pm2.5'][-10:]:
        if val > 150:
            decisions.append("🚨 Emergency: Stop Industrial Activity")
        elif val > 100:
            decisions.append("⚠ Reduce Traffic")
        else:
            decisions.append("✅ Safe")

    for d in decisions:
        print(d)