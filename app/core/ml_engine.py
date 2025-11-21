import os
from pathlib import Path
from catboost import CatBoostRegressor
from threading import Lock
from fastapi import HTTPException, status

class MLEngine:
    _instance = None
    _lock = Lock()
    _model = None

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(MLEngine, cls).__new__(cls)
        return cls._instance

    def load_model(self, model_path: str):
        """
        Loads the CatBoost model from the specified path.
        If the file is missing, it logs a warning and sets the model to None.
        """
        path = Path(model_path)
        if not path.exists():
            print(f"SEVERE WARNING: Model file not found at {path.absolute()}. Prediction service will be unavailable.")
            self._model = None
            return
        
        try:
            self._model = CatBoostRegressor()
            self._model.load_model(str(path))
            print(f"Model loaded successfully from {path.absolute()}")
        except Exception as e:
            print(f"ERROR: Failed to load model: {e}")
            self._model = None

    def predict(self, data):
        """
        Makes a prediction using the loaded model.
        Args:
            data: A list, numpy array, pandas DataFrame, or Series.
        Returns:
            The prediction result.
        Raises:
            HTTPException: If the model is not loaded (503).
        """
        if self._model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded. Please run the training script and restart the service."
            )
        
        return self._model.predict(data)

    def is_loaded(self) -> bool:
        return self._model is not None

# Global instance
ml_engine = MLEngine()
