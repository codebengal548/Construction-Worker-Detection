import cv2
import tempfile
import os
import numpy as np
import subprocess
from PIL import Image

# Predict on a single image
def predict_image(model, image: Image.Image):
    image_np = np.array(image)
    results = model.predict(source=image_np, save=False, conf=0.25)
    result = results[0]
    annotated_image = result.plot()

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])
        detections.append({
            "class_id": cls_id,
            "class_name": model.names[cls_id],
            "confidence": round(confidence, 2)
        })

    return annotated_image, detections

# Predict on a video
def predict_video(model, video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    temp_dir = tempfile.gettempdir()
    raw_output = os.path.join(temp_dir, "raw_output.avi")
    final_output = os.path.join(temp_dir, "output_video.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Raw video
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(raw_output, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, save=False, conf=0.25)
        result = results[0]
        annotated_frame = result.plot()
        out.write(annotated_frame)

    cap.release()
    out.release()

    # Re-encode using ffmpeg to ensure HTML5 compatibility
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", raw_output,
        "-vcodec", "libx264",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        final_output
    ]

    try:
        subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(final_output) and os.path.getsize(final_output) > 0:
            return final_output
    except Exception as e:
        print(f"FFMPEG failed: {e}")

    return None

