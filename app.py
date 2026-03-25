from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and features ONCE
model = joblib.load(os.path.join(BASE_DIR, "mayaai_price_model.pkl"))
model_features = joblib.load(os.path.join(BASE_DIR, "mayaai_features.pkl"))

app = FastAPI(title="MayaAI Price Prediction Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://propify-gamma.vercel.app",
        "https://propify-web.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# -------------------------------
# Input schema
# -------------------------------
class PropertyInput(BaseModel):
    city: str
    location: str
    property_type: str
    bedrooms: int
    bathrooms: int
    balconies: int
    area_sqft: float
    floor_num: int
    total_floor: int
    age: int
    furnish: int
    facing: int

# -------------------------------
# Helper: prepare input
# -------------------------------
def prepare_input(data: PropertyInput):
    row = pd.DataFrame([{
        "city": data.city.lower(),
        "location": data.location.lower(),
        "property_type": data.property_type.lower(),
        "bedrooms": data.bedrooms,
        "bathrooms": data.bathrooms,
        "balconies": data.balconies,
        "area_sqft": data.area_sqft,
        "floor_num": data.floor_num,
        "total_floor": data.total_floor,
        "age": data.age,
        "furnish": data.furnish,
        "facing": data.facing,
    }])

    # One-hot encode
    row = pd.get_dummies(row)

    # Align with training columns
    for col in model_features:
        if col not in row.columns:
            row[col] = 0

    row = row[model_features]

    return row

# -------------------------------
# Routes
# -------------------------------
@app.get("/")
def root():
    return {"status": "MayaAI ML service is running"}

@app.post("/predict")
def predict_price(data: PropertyInput):
    X = prepare_input(data)
    prediction = model.predict(X)[0]

    return {
        "predicted_price": round(float(prediction), 2)
    }
