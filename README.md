# 🌡️ Tokyo Temperature Forecast API

東京の翌日の平均気温を予測する REST API です。  
Open-Meteo API から取得した実際の気象データと、scikit-learn の機械学習モデルを組み合わせて予測を行います。

---

## アーキテクチャ

```
┌──────────────┐      ┌───────────────────┐      ┌──────────────────┐
│  Open-Meteo  │◄────►│  scripts/         │      │  model/          │
│  Archive API │      │  train_model.py   │─────►│  temperature_    │
│  (過去データ) │      │  (学習スクリプト)   │      │  model.pkl       │
└──────────────┘      └───────────────────┘      └────────┬─────────┘
                                                          │ ロード
┌──────────────┐      ┌───────────────────┐      ┌────────▼─────────┐
│  Open-Meteo  │◄────►│  app/main.py      │◄────►│  FastAPI         │
│  Archive API │      │  (直近データ取得)   │      │  GET /predict    │
│  (直近データ) │      └───────────────────┘      │  GET /           │
└──────────────┘                                  └──────────────────┘
```

## 予測アルゴリズム

**ラグ特徴量を用いた自己回帰アプローチ** を採用しています。

1. **ラグ特徴量の生成:** 過去 7 日間の日別平均気温 (`lag_1` 〜 `lag_7`) を特徴量として使用
2. **モデル:** `RandomForestRegressor` (n_estimators=200, max_depth=12) で翌日の気温を予測
3. **推論時:** Open-Meteo API から直近 7 日間の実測気温を取得し、ラグ特徴量としてモデルに入力

```
入力: [昨日の気温, 一昨日の気温, ..., 7日前の気温]
  ↓ RandomForestRegressor
出力: 明日の予測気温 (°C)
```

---

## プロジェクト構成

```
Study-Python-FastAPI/
├── app/
│   └── main.py              # FastAPI アプリケーション
├── model/
│   └── temperature_model.pkl # 学習済みモデル (学習後に生成)
├── scripts/
│   └── train_model.py       # データ取得 & モデル学習スクリプト
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

---

## セットアップ & 実行

### 前提条件

- Python 3.10 以上
- Docker（コンテナ実行の場合）

### ローカル実行

```bash
# 1. リポジトリをクローン
git clone https://github.com/<your-username>/Study-Python-FastAPI.git
cd Study-Python-FastAPI

# 2. 仮想環境を作成 & 有効化
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 依存パッケージをインストール
pip install -r requirements.txt

# 4. モデルを学習（Open-Meteo API からデータを取得）
python scripts/train_model.py

# 5. API サーバーを起動
uvicorn app.main:app --reload
```

サーバーが `http://localhost:8000` で起動します。

### Docker 実行

```bash
# イメージをビルド（ビルド時にモデル学習も実行されます）
docker build -t tokyo-forecast-api .

# コンテナを起動
docker run -p 8000:8000 tokyo-forecast-api
```

---

## API テスト

### ヘルスチェック

```bash
curl http://localhost:8000/
```

レスポンス:

```json
{
  "status": "ok",
  "message": "Tokyo Temperature Forecast API is running."
}
```

### 気温予測

```bash
curl http://localhost:8000/predict
```

レスポンス例:

```json
{
  "location": "Tokyo",
  "prediction_date": "2026-04-03",
  "predicted_temp_celsius": 15.3,
  "input_data": {
    "start_date": "2026-03-27",
    "end_date": "2026-04-02",
    "recent_temps_celsius": [12.1, 13.5, 14.2, 13.8, 15.0, 14.6, 15.2]
  },
  "model": "RandomForestRegressor (lag features)"
}
```

### Swagger UI

ブラウザで `http://localhost:8000/docs` にアクセスすると、対話形式で API をテストできます。

---

## ライセンス

MIT
