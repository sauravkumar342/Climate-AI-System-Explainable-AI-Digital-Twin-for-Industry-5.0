def resource_advisory(df):
    print("\n🌱 Resource Advisory...")

    if df['temp'].mean() > 30:
        print("🔥 High Temp → Cooling needed")
    else:
        print("✅ Normal condition")