"""
main.py
Orchestration script to run the full pipeline:
- generate data
- preprocess and create sliding windows
- train LSTM
- run baseline
- compute XAI
- evaluate and print results
"""
import os
from utils.data_generator import generate_synthetic_data
from utils.preprocessing import train_val_test_split, scale_df, create_sliding_windows
from models.lstm_model import build_lstm_model
from models.baseline_sarimax import sarimax_forecast
from utils.evaluation import rmse, mae, compare_models
from xai.shap_analysis import compute_shap_for_lstm, summarize_top_features
import numpy as np
import pandas as pd
import joblib

def run_pipeline():
    # 1. Data
    df = generate_synthetic_data(n_steps=2500, n_features=6)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/synthetic_data.csv", index=False)
    print("Data saved to data/synthetic_data.csv")

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    # 2. Split
    train, val, test = train_val_test_split(df, train_size=0.7, val_size=0.15)
    scaler, X_train_s, X_val_s, X_test_s = scale_df(train, val, test, feature_cols)

    # Save scaler for future use
    joblib.dump(scaler, "data/scaler.joblib")

    y_train = train["target"].values
    y_val = val["target"].values
    y_test = test["target"].values

    # 3. Sliding windows
    lookback = 48
    horizon = 1
    Xtr, ytr = create_sliding_windows(X_train_s, y_train, lookback=lookback, horizon=horizon)
    Xva, yva = create_sliding_windows(X_val_s, y_val, lookback=lookback, horizon=horizon)
    Xte, yte = create_sliding_windows(X_test_s, y_test, lookback=lookback, horizon=horizon)

    print("Window shapes:", Xtr.shape, ytr.shape, Xva.shape, yva.shape, Xte.shape, yte.shape)

    # 4. Model
    model = build_lstm_model(input_shape=(lookback, Xtr.shape[2]), horizon=horizon, hidden_units=64, n_layers=2, dropout=0.2, lr=1e-3)
    # Train
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=10, batch_size=64, verbose=2)

    # Predict
    ypred = model.predict(Xte).reshape(-1)
    # Evaluate
    results = {}
    results["LSTM"] = {"rmse": rmse(yte, ypred), "mae": mae(yte, ypred)}
    print("LSTM results:", results["LSTM"])

    # 5. Baseline: SARIMAX on last training target (note: small toy baseline)
    # Fit SARIMAX on training + val target
    combined = np.concatenate([y_train, y_val])
    try:
        baseline_pred = sarimax_forecast(combined, steps=len(yte))
        results["SARIMAX"] = {"rmse": rmse(yte, baseline_pred), "mae": mae(yte, baseline_pred)}
    except Exception as e:
        print("SARIMAX baseline failed:", e)

    print(compare_models(results))

    # 6. SHAP analysis (use a small background set to keep compute reasonable)
    feature_names = feature_cols
    try:
        shap_vals = compute_shap_for_lstm(model, Xtr[:200], Xte[:200])
        top = summarize_top_features(shap_vals, feature_names, top_k=3)
        print("Top 3 features by SHAP (feature, mean_abs_shap):", top)
        # Save small summary
        pd.DataFrame(top, columns=["feature", "mean_abs_shap"]).to_csv("data/shap_top3.csv", index=False)
    except Exception as e:
        print("SHAP failed (common on some platforms without GPU or if incompatible TF/shap versions):", e)

if __name__ == "__main__":
    run_pipeline()
