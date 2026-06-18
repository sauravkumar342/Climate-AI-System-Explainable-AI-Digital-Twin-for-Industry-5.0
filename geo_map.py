import pandas as pd
import folium
import os

def create_map():
    print("🗺 Creating Pollution Map...")

    df = pd.read_csv("data/dataset.csv")
    coords = pd.read_csv("data/city_coordinates.csv")

    df.columns = df.columns.str.lower()
    coords.columns = coords.columns.str.lower()

    merged = df.merge(coords, on="city")

    m = folium.Map(location=[20.59, 78.96], zoom_start=5)

    for _, row in merged.iterrows():
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=5,
            popup=f"{row['city']} AQI:{row['aqi']}",
            color='red'
        ).add_to(m)

    os.makedirs("outputs_graphs", exist_ok=True)
    m.save("outputs_graphs/map.html")

    print("✅ Map saved")