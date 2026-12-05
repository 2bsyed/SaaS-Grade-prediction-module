<div align="center">

# 📊 SaaS Grade Prediction Module

### FastAPI + CatBoost Microservice for Student SGPA & Risk Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Regressor-FFCC00?style=for-the-badge&logo=yandex&logoColor=black)](https://catboost.ai/)
[![Pydantic](https://img.shields.io/badge/Pydantic-Validated-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<p align="center">
  A containerized machine-learning microservice built for university management SaaS platforms. Loads a pre-trained <b>CatBoostRegressor</b> model (<code>grade_predictor.cbm</code>) at startup to predict next-semester SGPA, classify academic risk, and surface key contributing factors.
</p>

</div>

---

## ✨ Key Features

- **Lifespan Model Loading**: Loads `grade_predictor.cbm` once on FastAPI startup and exposes readiness via `/health`.
- **Strict Input Validation**: Pydantic schema (`StudentProfileInput`) validates 31 academic, demographic, habit, and attendance features.
- **Risk Classification & Explainability**: Returns `predicted_sgpa`, `risk_level`, and `contributing_factors` in a structured JSON response.
- **Container-Ready**: Lightweight `python:3.10-slim` Dockerfile for standalone or multi-service SaaS deployment.

---

## 🏗️ Request Flow

```mermaid
graph LR
    Client["🌐 SaaS Client / Gateway"] -->|POST /api/v1/prediction/sgpa| Router["⚡ FastAPI Router"]
    Router -->|Validate 31 Features| Schema["✅ Pydantic StudentProfileInput"]
    Schema -->|Preprocess Attendance & Order Features| Service["🛠️ Prediction Service"]
    Service -->|Inference| Model["🐱 CatBoostRegressor (grade_predictor.cbm)"]
    Model -->|SGPA + Risk + Factors| Client
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check returning `{"status": "healthy", "model_loaded": true}` |
| `POST` | `/api/v1/prediction/sgpa` | Predict next-semester SGPA, academic risk level, and contributing factors |

Interactive Swagger documentation is available at `http://localhost:8000/docs` when running locally.

---

## 📁 Project Structure

```text
SaaS-Grade-prediction-module/
├── app/
│   ├── main.py                          # FastAPI entry point & lifespan loader
│   ├── core/ml_engine.py                # CatBoost model wrapper
│   └── modules/grade_predictor/
│       ├── router.py                    # /api/v1/prediction routes
│       ├── schemas.py                   # Pydantic input/output models
│       ├── services.py                  # Feature preprocessing & inference logic
│       └── training.py                  # Model training pipeline
├── tests/                               # Integration tests & test runner
├── Students_Performance_data_set.csv    # Training dataset
├── grade_predictor.cbm                  # Trained CatBoost model artifact
├── Dockerfile                           # Container definition
└── requirements.txt                     # Python dependencies
```

---

## 🚀 Quickstart

### Option 1: Docker
```bash
docker build -t grade-predictor .
docker run -p 8000:8000 grade-predictor
```

### Option 2: Local Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Run Tests
```bash
pytest
```

---

## 📝 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
