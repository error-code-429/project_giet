from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

# Always load files relative to this script's location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

sms_model = joblib.load(r"D:\project giet\giet_hackathon\edge_sms_model.pkl")
sms_vectorizer = joblib.load(r"D:\project giet\giet_hackathon\edge_sms_vectorizer.pkl")

email_model = joblib.load(r"D:\project giet\giet_hackathon\edge_phishing_model.pkl")
email_vectorizer = joblib.load(r"D:\project giet\giet_hackathon\edge_vectorizer.pkl")

app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.post("/predict/sms")
def predict_sms(data: TextInput):
    X = sms_vectorizer.transform([data.text])
    pred = sms_model.predict(X)[0]
    return {"prediction": int(pred)}

@app.post("/predict/email")
def predict_email(data: TextInput):
    X = email_vectorizer.transform([data.text])
    pred = email_model.predict(X)[0]
    return {"prediction": int(pred)}