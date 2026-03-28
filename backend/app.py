import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app=FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)

class StrokeInput(BaseModel):
    age: float
    gender:str
    hypertension:str
    heart_disease:str
    ever_married:str
    work_type:str
    residence:str
    avg_glucose_level:float
    bmi: float
    smoking: str

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
MODEL_PATH=os.path.join(BASE_DIR,'..','models','stroke_model.pkl')
SCALER_PATH=os.path.join(BASE_DIR,'..','models','scaler.pkl')

try:
    with open(MODEL_PATH,'rb') as f:
        model=pickle.load(f)
    with open(SCALER_PATH,'rb') as f:
        scaler=pickle.load(f)
    print("FASTAPI:SCALER AND MODEL ARE LOADED")
except Exception as e:
    print(f"Error loading file:{e}")

@app.get("/")
def home():
    return {"status": "Online", "message": "Stroke Prediction API is ready for BioLink Dashboard"}

@app.post("/predict")
async def predict(data:StrokeInput):
    try:
        raw_features={
            'age':data.age,
            'hypertension': 1 if data.hypertension == 'Yes' else 0,
            'heart_disease': 1 if data.heart_disease == 'Yes' else 0,
            'avg_glucose_level': data.avg_glucose_level,
            'bmi': data.bmi,
            'gender_Male': 1 if data.gender == 'Male' else 0,
            'gender_Other': 1 if data.gender == 'Other' else 0,
            'ever_married_Yes': 1 if data.ever_married == 'Yes' else 0,
            'work_type_Never_worked': 1 if data.work_type == 'Never_worked' else 0,
            'work_type_Private': 1 if data.work_type == 'Private' else 0,
            'work_type_Self-employed': 1 if data.work_type == 'Self-employed' else 0,
            'work_type_children': 1 if data.work_type == 'children' else 0,
            'Residence_type_Urban': 1 if data.residence == 'Urban' else 0,
            'smoking_status_formerly smoked': 1 if data.smoking == 'formerly smoked' else 0,
            'smoking_status_never smoked': 1 if data.smoking == 'never smoked' else 0,
            'smoking_status_smokes': 1 if data.smoking == 'smokes' else 0

        }

        df_input=pd.DataFrame([raw_features])
        scaled_features=scaler.transform(df_input)
        probability=model.predict_proba(scaled_features)[0][1]

        return{
            "success":True,
            "probability":round(float(probability),4),
            "risk_level": "High" if  probability>0.5 else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1", port=5000)


