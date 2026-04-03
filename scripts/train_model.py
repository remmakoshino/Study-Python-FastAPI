"""
東京の日別平均気温データを取得し、ラグ特徴量ベースの
RandomForestRegressor モデルを学習・保存するスクリプト。
"""

import pathlib
import httpx
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# ── 設定 ─────────────────────────────────────────────
LATITUDE = 35.6895  # 東京
LONGITUDE = 139.6917
LAG_DAYS = 7
MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "temperature_model.pkl"

# Open-Meteo Archive API — 過去 3 年分を取得
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_historical_data() -> pd.DataFrame:
    """Open-Meteo API から東京の日別平均気温を取得する。"""
    from datetime import date, timedelta

    end_date = date.today() - timedelta(days=1)  # 前日まで
    start_date = end_date - timedelta(days=365 * 3)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_mean",
        "timezone": "Asia/Tokyo",
    }

    print(f"データ取得中: {start_date} → {end_date} ...")
    resp = httpx.get(OPEN_METEO_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(data["daily"]["time"]),
            "temp_mean": data["daily"]["temperature_2m_mean"],
        }
    )
    df = df.dropna().sort_values("date").reset_index(drop=True)
    print(f"取得レコード数: {len(df)}")
    return df


def create_lag_features(df: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """過去 N 日間の気温をラグ特徴量として生成する。"""
    df = df.copy()
    for i in range(1, lag_days + 1):
        df[f"lag_{i}"] = df["temp_mean"].shift(i)
    df = df.dropna().reset_index(drop=True)
    return df


def train_and_save() -> None:
    """データ取得 → 特徴量生成 → 学習 → モデル保存。"""
    df = fetch_historical_data()
    df = create_lag_features(df)

    feature_cols = [f"lag_{i}" for i in range(1, LAG_DAYS + 1)]
    X = df[feature_cols].values
    y = df["temp_mean"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"テスト MAE: {mae:.2f} °C")
    print(f"テスト RMSE: {rmse:.2f} °C")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"モデル保存先: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
