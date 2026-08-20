"""
FastAPI backend for the Bengaluru Traffic Congestion Predictor demo.

Run this from your project folder (with traffic-ml env active):
    uvicorn app:app --reload

Then open http://127.0.0.1:8000 in your browser (serves the frontend too),
or hit the API directly at http://127.0.0.1:8000/docs for interactive testing.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Bengaluru Traffic Congestion Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load trained model bundle once at startup ----
bundle = joblib.load('congestion_model.joblib')
model = bundle['model']
feature_cols = bundle['feature_cols']
TARGET = bundle['target']
VOLUME_COL = bundle['volume_col']
SPEED_COL = bundle['speed_col']
TRAVEL_TIME_COL = bundle['travel_time_col']
TRANSIT_USAGE_COL = bundle['transit_usage_col']
feature_defaults = bundle['feature_defaults']
areas_summary = bundle.get('areas_summary', [])


class TrafficInput(BaseModel):
    traffic_volume: float = Field(..., description="Number of vehicles observed")
    average_speed: float = Field(..., description="Average speed (km/h)")
    travel_time_index: float = Field(..., description="Travel time delay index")
    public_transport_usage: float = Field(..., description="Public transport usage level")
    # Optional policy simulation multipliers (1.0 = no change)
    bus_lane_multiplier: float = 1.0
    transit_multiplier: float = 1.0
    carpool_multiplier: float = 1.0


def build_feature_row(inp: TrafficInput, assumed_congestion: float) -> pd.DataFrame:
    """
    Reconstructs a full feature row matching training-time columns.
    Any column not directly provided by the user is filled with the
    dataset median (stored at training time) so the model still gets
    a complete, realistic input vector.
    """
    row = dict(feature_defaults)  # start from medians for every feature
    row[VOLUME_COL] = inp.traffic_volume
    row[SPEED_COL] = inp.average_speed
    row[TRAVEL_TIME_COL] = inp.travel_time_index
    row[TRANSIT_USAGE_COL] = inp.public_transport_usage

    # Recompute engineered features using an assumed congestion level
    # (chicken-and-egg: FWI/BLI/TE depend on congestion, which is what
    # we're predicting -- we bootstrap with the dataset's median congestion,
    # then apply user's policy multipliers on top)
    row['Fuel_Wastage_Index'] = (assumed_congestion * inp.travel_time_index) / (inp.average_speed + 1e-6)
    row['Bus_Lane_Impact'] = (inp.public_transport_usage * assumed_congestion * inp.traffic_volume) / 10000 * inp.bus_lane_multiplier
    row['Carpool_Efficiency'] = (inp.traffic_volume / (inp.average_speed + 1)) * inp.carpool_multiplier
    row['Transit_Efficiency'] = ((inp.public_transport_usage * inp.average_speed) / (assumed_congestion + 1)) * inp.transit_multiplier

    df_row = pd.DataFrame([row])[feature_cols]
    return df_row


@app.post("/predict")
def predict(inp: TrafficInput):
    # Two-pass prediction: first pass with median congestion assumption
    # to compute engineered features, second pass refines using that estimate
    assumed = feature_defaults.get(TARGET, 50.0) if TARGET in feature_defaults else 50.0
    row1 = build_feature_row(inp, assumed_congestion=assumed)
    pred1 = float(model.predict(row1)[0])

    row2 = build_feature_row(inp, assumed_congestion=pred1)
    pred2 = float(model.predict(row2)[0])

    return {
        "predicted_congestion": round(pred2, 2),
        "note": "Congestion Level prediction (paper's scale, typically 0-100)."
    }


@app.post("/simulate_policy")
def simulate_policy(inp: TrafficInput):
    """Returns baseline vs. policy-adjusted congestion for each lever."""
    assumed = feature_defaults.get(TARGET, 50.0) if TARGET in feature_defaults else 50.0

    baseline_input = inp.model_copy(update={
        "bus_lane_multiplier": 1.0, "transit_multiplier": 1.0, "carpool_multiplier": 1.0
    })
    baseline_row = build_feature_row(baseline_input, assumed_congestion=assumed)
    baseline_pred = float(model.predict(baseline_row)[0])

    scenarios = {}
    for name, update in [
        ("bus_lane_priority", {"bus_lane_multiplier": 1.3}),
        ("transit_improvement", {"transit_multiplier": 1.3}),
        ("carpool_adoption", {"carpool_multiplier": 0.7}),
    ]:
        sim_input = inp.model_copy(update=update)
        sim_row = build_feature_row(sim_input, assumed_congestion=baseline_pred)
        sim_pred = float(model.predict(sim_row)[0])
        pct_change = ((sim_pred - baseline_pred) / baseline_pred) * 100
        scenarios[name] = {
            "predicted_congestion": round(sim_pred, 2),
            "pct_change_vs_baseline": round(pct_change, 2)
        }

    return {
        "baseline_congestion": round(baseline_pred, 2),
        "scenarios": scenarios
    }


@app.get("/areas")
def get_areas():
    """Returns area-level averages with coordinates, for the map view."""
    return {"areas": areas_summary}


@app.get("/feature_info")
def feature_info():
    """Returns feature names the model was trained on (for debugging/UI)."""
    return {"feature_cols": feature_cols, "target": TARGET}


# ---- Serve the frontend ----
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse("static/index.html")
