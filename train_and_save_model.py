"""
Trains the XGBoost congestion model on the Bengaluru traffic dataset and
saves it (plus feature engineering metadata) to disk so the FastAPI app
can load it instantly without retraining.

Run this ONCE from your project folder (with traffic-ml env active):
    python train_and_save_model.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# ---- EDIT THESE to match your dataset's actual column names ----
DATA_PATH = './data/Banglore_traffic_Dataset.csv'
TARGET = 'Congestion_Level'
VOLUME_COL = 'Traffic_Volume'
SPEED_COL = 'Average_Speed'
TRAVEL_TIME_COL = 'Travel_Time_Index'
TRANSIT_USAGE_COL = 'Public_Transport_Usage'
# ------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.replace(' ', '_')
df = df.drop_duplicates()

numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Feature engineering (same formulas as the paper / notebook)
df['Fuel_Wastage_Index'] = (df[TARGET] * df[TRAVEL_TIME_COL]) / (df[SPEED_COL] + 1e-6)
df['Bus_Lane_Impact'] = (df[TRANSIT_USAGE_COL] * df[TARGET] * df[VOLUME_COL]) / 10000
df['Carpool_Efficiency'] = df[VOLUME_COL] / (df[SPEED_COL] + 1)
df['Transit_Efficiency'] = (df[TRANSIT_USAGE_COL] * df[SPEED_COL]) / (df[TARGET] + 1)

date_cols = [c for c in df.columns if 'date' in c.lower()]
exclude = [TARGET] + date_cols
non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
exclude += [c for c in non_numeric if c not in date_cols]

feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]

X = df[feature_cols]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
model.fit(X_train, y_train)

from sklearn.metrics import r2_score
print(f"Test R2: {r2_score(y_test, model.predict(X_test)):.4f}")

# Save model + everything the API needs to reconstruct features from raw user input
# ---- Area-level aggregation for the map view ----
# Known lat/lon for common Bengaluru areas (approx locality centers).
# Any area in the dataset not in this dict is skipped on the map (still
# usable via manual sliders).
AREA_COORDS = {
    "Indiranagar": (12.9719, 77.6412),
    "Koramangala": (12.9352, 77.6245),
    "Whitefield": (12.9698, 77.7500),
    "MG Road": (12.9757, 77.6076),
    "Electronic City": (12.8452, 77.6602),
    "Jayanagar": (12.9308, 77.5838),
    "HSR Layout": (12.9116, 77.6389),
    "Marathahalli": (12.9569, 77.7011),
    "Hebbal": (13.0358, 77.5970),
    "Yeshwanthpur": (13.0284, 77.5546),
    "Banashankari": (12.9251, 77.5468),
    "BTM Layout": (12.9166, 77.6101),
    "Malleshwaram": (13.0035, 77.5709),
    "Rajajinagar": (12.9893, 77.5526),
    "JP Nagar": (12.9077, 77.5851),
    "Bellandur": (12.9257, 77.6761),
    "Sarjapur Road": (12.9010, 77.6874),
    "KR Puram": (13.0079, 77.6961),
    "Yelahanka": (13.1007, 77.5963),
    "Domlur": (12.9611, 77.6387),
}

AREA_COL = 'Area_Name' if 'Area_Name' in df.columns else None
areas_summary = []
if AREA_COL:
    grouped = df.groupby(AREA_COL).agg({
        TARGET: 'mean',
        VOLUME_COL: 'mean',
        SPEED_COL: 'mean',
        TRAVEL_TIME_COL: 'mean',
        TRANSIT_USAGE_COL: 'mean',
    }).reset_index()

    for _, row in grouped.iterrows():
        name = row[AREA_COL]
        if name in AREA_COORDS:
            lat, lon = AREA_COORDS[name]
            areas_summary.append({
                "name": name,
                "lat": lat,
                "lon": lon,
                "avg_congestion": round(float(row[TARGET]), 1),
                "avg_traffic_volume": round(float(row[VOLUME_COL]), 0),
                "avg_speed": round(float(row[SPEED_COL]), 1),
                "avg_travel_time_index": round(float(row[TRAVEL_TIME_COL]), 2),
                "avg_public_transport_usage": round(float(row[TRANSIT_USAGE_COL]), 1),
            })

print(f"Matched {len(areas_summary)} areas to map coordinates out of {grouped.shape[0] if AREA_COL else 0} dataset areas")
if AREA_COL and len(areas_summary) < grouped.shape[0]:
    unmatched = set(grouped[AREA_COL]) - set(a['name'] for a in areas_summary)
    print(f"Unmatched (no coords, add to AREA_COORDS if needed): {unmatched}")

bundle = {
    'model': model,
    'feature_cols': feature_cols,
    'target': TARGET,
    'volume_col': VOLUME_COL,
    'speed_col': SPEED_COL,
    'travel_time_col': TRAVEL_TIME_COL,
    'transit_usage_col': TRANSIT_USAGE_COL,
    'feature_defaults': X.median().to_dict(),  # used to fill in fields the user doesn't provide
    'areas_summary': areas_summary,
}
joblib.dump(bundle, 'congestion_model.joblib')
print("Saved congestion_model.joblib")
print(f"Feature columns ({len(feature_cols)}): {feature_cols}")
