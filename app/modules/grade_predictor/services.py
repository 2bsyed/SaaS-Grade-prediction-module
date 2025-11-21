from app.core.ml_engine import ml_engine
from app.modules.grade_predictor.schemas import StudentProfileInput, PredictionResponse
import pandas as pd
import os

MODEL_PATH = "grade_predictor.cbm"

def get_model_path():
    # In a real app, this might come from config
    return os.path.abspath(MODEL_PATH)

def preprocess_attendance(value: str) -> float:
    if '-' in value:
        try:
            start, end = value.split('-')
            return (float(start) + float(end)) / 2
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0

async def predict_sgpa(input_data: StudentProfileInput) -> PredictionResponse:
    # Ensure model is loaded
    if not ml_engine.is_loaded():
        try:
            ml_engine.load_model(get_model_path())
        except FileNotFoundError:
            # In a real app, we might want to handle this differently or ensure it's loaded at startup
            raise RuntimeError("Model file missing.")

    # Convert Pydantic model to dict
    data_dict = input_data.model_dump()
    
    # Preprocess specific fields
    data_dict['average_attendance'] = preprocess_attendance(data_dict['average_attendance'])
    
    # Define feature order matching the training data (CSV order -> Mapped names)
    feature_order = [
        'admission_year', 'gender', 'age', 'hsc_passing_year', 'program', 'current_semester',
        'has_scholarship', 'uses_transportation', 'study_hours_daily', 'study_sessions_daily',
        'learning_mode', 'uses_smartphone', 'has_pc', 'social_media_hours_daily',
        'english_proficiency', 'average_attendance', 'fallen_in_probation', 'got_suspension',
        'attends_consultancy', 'skills', 'skill_development_hours_daily', 'interested_area',
        'relationship_status', 'engaged_co_curricular', 'living_with', 'has_health_issues',
        'has_physical_disabilities', 'current_cgpa', 'credits_completed', 'monthly_family_income'
    ]
    
    df = pd.DataFrame([data_dict])
    
    # Enforce column order
    df = df[feature_order]
    
    # Predict
    prediction = ml_engine.predict(df)
    predicted_score = float(prediction[0])
    
    # Derive Risk Level
    if predicted_score < 2.5:
        risk_level = "High"
    elif predicted_score < 3.0:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    # Contributing Factors (Simple Logic for now as SHAP is expensive/complex to wire up quickly)
    # We can check for known negative factors
    factors = []
    if data_dict['average_attendance'] < 80:
        factors.append("Low Attendance")
    if data_dict['study_hours_daily'] < 2:
        factors.append("Low Study Hours")
    if data_dict['social_media_hours_daily'] > 4:
        factors.append("High Social Media Usage")
    if data_dict['fallen_in_probation'] == "Yes":
        factors.append("History of Probation")

    if data_dict['current_cgpa'] < 2.5:
        factors.append("Low Current CGPA")
        
    return PredictionResponse(
        predicted_sgpa=round(predicted_score, 2),
        risk_level=risk_level,
        contributing_factors=factors
    )
