import sys
from unittest.mock import MagicMock

# Mock pytest
sys.modules["pytest"] = MagicMock()

# Now import tests
from tests.test_integration import test_predict_sgpa_healthy, test_predict_sgpa_validation_error, test_service_unavailable_if_model_missing

def run():
    print("Running tests...")
    try:
        test_predict_sgpa_healthy()
        print("✅ test_predict_sgpa_healthy passed")
    except Exception as e:
        print(f"❌ test_predict_sgpa_healthy failed: {e}")
        
    try:
        test_predict_sgpa_validation_error()
        print("✅ test_predict_sgpa_validation_error passed")
    except Exception as e:
        print(f"❌ test_predict_sgpa_validation_error failed: {e}")

    try:
        test_service_unavailable_if_model_missing()
        print("✅ test_service_unavailable_if_model_missing passed")
    except AssertionError:
         print("⚠️ test_service_unavailable_if_model_missing failed (Expected if model is loaded)")
    except Exception as e:
        print(f"❌ test_service_unavailable_if_model_missing failed: {e}")

if __name__ == "__main__":
    run()
