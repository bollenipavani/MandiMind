import os
import json
import hashlib
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def retrain_if_new_data(data):

    os.makedirs("src", exist_ok=True)

    model_path = "src/linear_model.pkl"
    hash_path = "src/model_data_hash.txt"
    metrics_path = "src/model_metrics.json"
    temp_model_path = "src/linear_model_temp.pkl"

    df = data.copy()

    # Clean data
    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    df["p_modal"] = pd.to_numeric(df["p_modal"], errors="coerce")

    df = df.dropna(
        subset=["t", "market_name", "variety", "p_modal"]
    )

    df = df.sort_values("t")

    df = df.drop_duplicates(
        subset=["market_name", "t", "variety"],
        keep="last"
    )

    # Detect new data
    hash_columns = ["t", "market_name", "variety", "p_modal"]

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            df[hash_columns], index=False
        ).values.tobytes()
    ).hexdigest()

    if os.path.exists(hash_path):
        with open(hash_path, "r") as file:
            if file.read().strip() == data_hash:
                return False, None, None

    # Feature engineering
    df = df.sort_values(
        ["market_name", "variety", "t"]
    ).copy()

    group = df.groupby(["market_name", "variety"])

    df["lag_1"] = group["p_modal"].shift(1)
    df["lag_2"] = group["p_modal"].shift(2)
    df["lag_3"] = group["p_modal"].shift(3)

    df["rolling_avg_3"] = group["p_modal"].transform(
        lambda x: x.shift(1).rolling(3).mean()
    )

    df["rolling_avg_5"] = group["p_modal"].transform(
        lambda x: x.shift(1).rolling(5).mean()
    )

    df["year"] = df["t"].dt.year
    df["month"] = df["t"].dt.month
    df["day"] = df["t"].dt.day
    df["day_of_week"] = df["t"].dt.dayofweek

    features = [
        "year", "month", "day", "day_of_week",
        "lag_1", "lag_2", "lag_3",
        "rolling_avg_3", "rolling_avg_5"
    ]

    df = df.dropna(subset=features + ["p_modal"])

    # Chronological split
    unique_dates = sorted(df["t"].unique())

    if len(unique_dates) < 10:
       if os.path.exists(model_path):
           os.remove(model_path)
       return False, None, None

    split_date = unique_dates[int(len(unique_dates) * 0.8)]

    train = df[df["t"] < split_date]
    test = df[df["t"] >= split_date]

    if len(train) == 0 or len(test) < 5:
       if os.path.exists(model_path):
          os.remove(model_path)
       return False, None, None

    X_train = train[features]
    y_train = train["p_modal"]

    X_test = test[features]
    y_test = test["p_modal"]

    # Three models
    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}

    # Train and evaluate
    for name, candidate in models.items():

        candidate.fit(X_train, y_train)

        predictions = candidate.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        if not np.isfinite([mae, rmse]).all():
            return False, None, None

        results[name] = {
            "MAE": float(mae),
            "RMSE": float(rmse)
        }

    # Select best model
    best_name = min(
        results,
        key=lambda name: (
            results[name]["MAE"],
            results[name]["RMSE"]
        )
    )

    # Retrain winner on all available data
    best_model = models[best_name]
    best_model.fit(df[features], df["p_modal"])

    # Save model safely
    joblib.dump(best_model, temp_model_path)
    os.replace(temp_model_path, model_path)

    # Save metrics and selected model
    with open(metrics_path, "w") as file:
        json.dump({
            "results": results,
            "best_model": best_name,
            "training_date": str(pd.Timestamp.now())
        }, file, indent=4)

    with open(hash_path, "w") as file:
        file.write(data_hash)

    return True, results, best_name