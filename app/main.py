"""
東京の気温を予測する FastAPI アプリケーション。
起動時に学習済みモデルをロードし、Open-Meteo API から直近データを取得して
翌日の予測気温を返す。
"""

import pathlib
from contextlib import asynccontextmanager
from datetime import date, timedelta

import httpx
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException

# ── 設定 ─────────────────────────────────────────────
LATITUDE = 35.6895
LONGITUDE = 139.6917
LAG_DAYS = 7
MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "model" / "temperature_model.pkl"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# モデルを保持するグローバル変数
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """起動時にモデルをロードする。"""
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"学習済みモデルが見つかりません: {MODEL_PATH}\n"
            "先に `python scripts/train_model.py` を実行してください。"
        )
    model = joblib.load(MODEL_PATH)
    print(f"モデルをロードしました: {MODEL_PATH}")
    yield


app = FastAPI(
    title="Tokyo Temperature Forecast API",
    description="東京の翌日の平均気温を予測する API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def health_check():
    """ヘルスチェック用エンドポイント。"""
    return {"status": "ok", "message": "Tokyo Temperature Forecast API is running."}


@app.get("/predict")
async def predict_temperature():
    """
    Open-Meteo API から直近 N 日間の気温を取得し、
    学習済みモデルで翌日の平均気温を予測して返す。
    """
    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=LAG_DAYS - 1)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_mean",
        "timezone": "Asia/Tokyo",
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(OPEN_METEO_URL, params=params)
            resp.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Open-Meteo API へのリクエストに失敗しました: {e}",
        )

    data = resp.json()
    temps = data["daily"]["temperature_2m_mean"]

    if len(temps) < LAG_DAYS or any(t is None for t in temps):
        raise HTTPException(
            status_code=502,
            detail="直近の気温データが不十分です。",
        )

    # ラグ特徴量を作成 (lag_1=昨日, lag_2=一昨日, ...)
    features = np.array(list(reversed(temps))).reshape(1, -1)
    prediction = float(model.predict(features)[0])

    return {
        "location": "Tokyo",
        "prediction_date": (date.today()).isoformat(),
        "predicted_temp_celsius": round(prediction, 1),
        "input_data": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "recent_temps_celsius": temps,
        },
        "model": "RandomForestRegressor (lag features)",
    }
