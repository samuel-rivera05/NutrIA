import sys
import types
import pytest

# Mock heavy native dependencies so tests can run in CI without CV libs
cv2_mock = types.SimpleNamespace(imread=lambda path: None)
ultra_mock = types.SimpleNamespace(
    YOLO=lambda model_path: types.SimpleNamespace(
        predict=lambda source, conf, iou, verbose=False: [],
        names=[]
    )
)

sys.modules['cv2'] = cv2_mock
sys.modules['ultralytics'] = ultra_mock
# Minimal numpy mock to avoid heavy dependency during import
numpy_mock = types.ModuleType('numpy')
numpy_mock.ndarray = object
sys.modules['numpy'] = numpy_mock

from src.models.yolo_detector import FoodDetector


def test_detect_invalid_path_raises():
    detector = FoodDetector(model_path="yolov8n.pt")
    with pytest.raises(ValueError):
        detector.detect("non_existent_image.jpg")
