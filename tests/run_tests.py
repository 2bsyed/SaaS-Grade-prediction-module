from fastapi.testclient import TestClient
from app.main import app
from app.core.ml_engine import ml_engine
import sys

# Initialize TestClient
client = TestClient(app)

def run_tests():
    print("Running integration tests...")
    
    # Ensure model is loaded
    if not ml_engine.is_loaded():
        print("Model not loaded. Attempting to load...")
        try:
            ml_engine.load_model("grade_predictor.cbm")
        except Exception as e:
            print(f"Failed to load model: {e}")

    # Test 1: Healthy Prediction
    print("\nTest 1: Healthy Prediction")
    payload = {
        "gender": "Male",
        "age": 22,
        "monthly_family_income": 50000,
        "living_with": "Family",
        "relationship_status": "Single",
        "program": "BCSE",
        "current_semester": 4,
        "hsc_passing_year": 2020,
        "admission_year": 2021,
        "credits_completed": 36,
        "current_cgpa": 3.15,
        "study_hours_daily": 4,
        "study_sessions_daily": 2,
        "social_media_hours_daily": 2,
        "skill_development_hours_daily": 1,
        "average_attendance": "90-95",
        "learning_mode": "Offline",
        "english_proficiency": "Intermediate",
        "interested_area": "Programming",
        "skills": "Python",
        "has_scholarship": "Yes",
        "uses_transportation": "No",
        "uses_smartphone": "Yes",
        "has_pc": "Yes",
        "fallen_in_probation": "No",
        "got_suspension": "No",
        "attends_consultancy": "Yes",
        "engaged_co_curricular": "No",
        "has_health_issues": "No",
        "has_physical_disabilities": "No"
    }
    
    try:
        response = client.post("/api/v1/prediction/sgpa", json=payload)
        if response.status_code == 200:
            data = response.json()
            print("✅ Success: Got 200 OK")
            print(f"   Predicted SGPA: {data.get('predicted_sgpa')}")
            print(f"   Risk Level: {data.get('risk_level')}")
        elif response.status_code == 503:
            print("⚠️ Warning: Got 503 Service Unavailable (Model missing?)")
        else:
            print(f"❌ Failed: Got {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"❌ Exception: {e}")

    # Test 2: Validation Error
    print("\nTest 2: Validation Error")
    bad_payload = {
        "gender": "Male",
        "age": 22,
        "study_hours_daily": 50 # Invalid
    }
    response = client.post("/api/v1/prediction/sgpa", json=bad_payload)
    if response.status_code == 422:
        print("✅ Success: Got 422 Unprocessable Entity (Expected)")
    else:
        print(f"❌ Failed: Got {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    run_tests()
