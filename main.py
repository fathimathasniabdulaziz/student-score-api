from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

class StudentData(BaseModel):
    hours_studied: float
    attendance: float
@app.get("/")
def home():
    return {"message": "Student Score Prediction API"}
@app.post("/predict")
def predict_score(data: StudentData):
    features = np.array([[data.hours_studied, data.attendance]])
    prediction = model.predict(features)
    return {"predicted_score": round(float(prediction[0]), 2)}

