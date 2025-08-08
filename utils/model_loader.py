import os
from ultralytics import YOLO

def load_model(model_path: str = None):
    """
    Loads a YOLOv8 model using the Ultralytics library.

    Parameters:
        model_path (str): Optional path to the YOLOv8 model (.pt file)

    Returns:
        YOLO: An instance of the YOLO model ready for inference
    """
    try:
        if model_path and os.path.exists(model_path):
            model = YOLO(model_path)
        else:
            model = YOLO('yolov8n.pt')  # fallback model
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model: {str(e)}")
