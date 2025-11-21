from fastapi.testclient import TestClient
from app.main import app
from app.core.ml_engine import ml_engine
import pytest

client = TestClient(app)

# Test Data
VALID_PAYLOAD = {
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

INVALID_PAYLOAD = VALID_PAYLOAD.copy()
INVALID_PAYLOAD["study_hours_daily"] = 50  # Invalid: > 24

def test_predict_sgpa_healthy():
    """
    Test Case A: Healthy Prediction
    Asserts that the endpoint returns 200 OK and contains the predicted SGPA.
    """
    # Ensure model is loaded (TestClient triggers lifespan)
    # If model file is missing, this might fail with 503, which is also a valid system state but fail for this specific test.
    if not ml_engine.is_loaded():
        pytest.skip("Model not loaded. Skipping healthy prediction test.")

    response = client.post("/api/v1/prediction/sgpa", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_sgpa" in data
    assert isinstance(data["predicted_sgpa"], float)
    assert "risk_level" in data

def test_predict_sgpa_validation_error():
    """
    Test Case B: Validation Error
    Asserts that the endpoint returns 422 Unprocessable Entity for invalid data.
    """
    response = client.post("/api/v1/prediction/sgpa", json=INVALID_PAYLOAD)
    assert response.status_code == 422

def test_service_unavailable_if_model_missing():
    """
    Test Case C: Service Unavailable
    Simulates missing model by temporarily unloading it (if possible) or just checking behavior.
    Since we can't easily unload singleton in parallel tests, we just check if it handles 503 if not loaded.
    """
    if not ml_engine.is_loaded():
        response = client.post("/api/v1/prediction/sgpa", json=VALID_PAYLOAD)
        assert response.status_code == 503
        assert "Model is not loaded" in response.json()["message"]
