# Bengaluru Traffic Congestion Predictor — Local Demo

## Setup (run once)

```bash
conda activate traffic-ml
pip install -r requirements.txt
```

## Step 1: Train and save the model

Edit the column names at the top of `train_and_save_model.py` to match
your actual Kaggle CSV columns (check with `df.columns` in your notebook
if unsure), then run:

```bash
python train_and_save_model.py
```

This creates `congestion_model.joblib` in this folder — the trained
XGBoost model plus everything the API needs to reconstruct features.

## Step 2: Start the backend + website

```bash
uvicorn app:app --reload
```

Open your browser to:

```
http://127.0.0.1:8000
```

That's the live demo — adjust the sliders (traffic volume, speed, travel
time index, public transport usage), click "Run Prediction," and you'll
see the model's live congestion estimate plus policy simulation results
(bus lane priority, transit improvement, carpool adoption).

Interactive API docs (for testing endpoints directly) are at:

```
http://127.0.0.1:8000/docs
```

## Files

- `train_and_save_model.py` — trains XGBoost on your dataset, saves `congestion_model.joblib`
- `app.py` — FastAPI backend: `/predict` and `/simulate_policy` endpoints, serves the frontend
- `static/index.html` — the dashboard UI (vanilla HTML/CSS/JS, no build step needed)
- `requirements.txt` — Python dependencies

## Notes

- The model uses the dataset's median values to fill in any feature the
  UI doesn't directly expose (e.g. Incident Reports, Road Capacity
  Utilization) — so predictions reflect a "typical" scenario for those
  fields, adjusted for whatever you changed in the sliders.
- Policy simulation multiplies the engineered Bus_Lane_Impact,
  Transit_Efficiency, and Carpool_Efficiency features, then re-runs the
  prediction — same approach as the notebook's Section 8.
