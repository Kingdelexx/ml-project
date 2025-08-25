#!/usr/bin/env python
# train.py — reproducible training script
# Run: python train.py
import os, json, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

DATA_PATH = "data/student_performance.csv"
TARGET = "First_Year_GPA_Average_minmax"
MODEL_OUT = "artifacts/student_success_pipeline.joblib"
SCHEMA_OUT = "artifacts/schema.json"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

def is_engineered(col: str) -> bool:
    if col.endswith("_standardized") or col.endswith("_minmax"):
        return True
    if col.startswith("Gender_") or col.startswith("Preferred_Class_Time_") or col.startswith("Financial_support_"):
        return True
    return False

def is_leakage(col: str) -> bool:
    return col.startswith("First_Year")

def main():
    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise SystemExit(f"Target {TARGET} not found in dataset columns.")

    feature_cols = [c for c in df.columns if c != TARGET and not is_engineered(c) and not is_leakage(c)]
    categorical = [c for c in feature_cols if df[c].dtype == "object"]
    numeric = [c for c in feature_cols if c not in categorical]

    X = df[feature_cols].copy()
    y = df[TARGET].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    numeric_tf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_tf = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    preprocessor = ColumnTransformer([("num", numeric_tf, numeric), ("cat", categorical_tf, categorical)])

    pipe = make_pipeline(preprocessor, LinearRegression())

    if len(X_train) >= CV_FOLDS:
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=CV_FOLDS, scoring="r2")
        cv_rmse = np.sqrt(-cross_val_score(pipe, X_train, y_train, cv=CV_FOLDS, scoring="neg_mean_squared_error"))
        print(f"CV R^2: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
        print(f"CV RMSE: {cv_rmse.mean():.4f}")
    else:
        print("CV skipped (not enough rows for given folds).")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    from sklearn.metrics import r2_score
    r2 = r2_score(y_test, y_pred)

    print(f"Test MSE:  {mse:.4f}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test MAE:  {mae:.4f}")
    print(f"Test R^2:  {r2:.4f}")

    os.makedirs(Path(MODEL_OUT).parent, exist_ok=True)
    joblib.dump(pipe, MODEL_OUT)
    print("Saved model to", MODEL_OUT)

    schema = {
        "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
        "target": TARGET,
        "features_all": feature_cols,
        "categorical": categorical,
        "numeric": numeric,
        "categories": {c: sorted([str(x) for x in pd.Series(df[c].dropna().unique()).tolist()]) for c in categorical},
    }
    os.makedirs(Path(SCHEMA_OUT).parent, exist_ok=True)
    with open(SCHEMA_OUT, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print("Saved schema to", SCHEMA_OUT)

if __name__ == "__main__":
    main()
