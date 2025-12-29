from fastapi import FastAPI
from contextlib import asynccontextmanager
import joblib
import numpy as np
import os
from prometheus_fastapi_instrumentator import Instrumentator

# Глобальна змінна для моделі
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Цей код виконується ПЕРЕД запуском сервера
    print("Loading model...")
    # Завантажуємо файл, який ми скопіюємо в Docker
    if os.path.exists("model.joblib"):
        ml_models["regr"] = joblib.load("model.joblib")
        print("Model loaded successfully!")
    else:
        print("Warning: Model file not found!")
        ml_models["regr"] = None
    yield
    # Цей код виконується ПІСЛЯ зупинки (очистка пам'яті)
    ml_models.clear()

app = FastAPI(lifespan=lifespan)
Instrumentator().instrument(app).expose(app)

@app.get("/")
def read_root():
    return {"status": "Real ML Model Service", "type": "LinearRegression"}

@app.get("/predict/{value}")
def predict(value: float):
    if ml_models["regr"] is None:
        return {"error": "Model not loaded"}
    
    # Робимо передбачення через Scikit-learn
    # model.predict приймає 2D масив [[value]]
    prediction = ml_models["regr"].predict(np.array([[value]]))[0]
    
    return {
        "input": value,
        "prediction": round(prediction, 4),
        "source": "scikit-learn model test"
    }