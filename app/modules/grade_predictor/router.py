from fastapi import APIRouter, HTTPException, status
from app.modules.grade_predictor.schemas import StudentProfileInput, PredictionResponse
from app.modules.grade_predictor.services import predict_sgpa

router = APIRouter(
    prefix="/api/v1/prediction",
    tags=["Grade Prediction"]
)

@router.post("/sgpa", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict_student_sgpa(input_data: StudentProfileInput):
    """
    Predicts the student's next semester SGPA based on their profile and habits.
    """
    try:
        result = await predict_sgpa(input_data)
        return result
    except RuntimeError as e:
        # Model not loaded or missing
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )
