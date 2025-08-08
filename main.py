import streamlit as st
from PIL import Image
import tempfile
from utils.model_loader import load_model
from utils.predictor import predict_image, predict_video

# Streamlit page setup
st.set_page_config(
    page_title="Construction Worker Detection",
    page_icon="👷",
    layout="wide"
)

# Modern UI CSS
st.markdown("""
    <style>
        .main {
            background-color: #f5f7fa;
        }
        .stButton>button {
            background-color: #ff7f50;
            color: white;
            border-radius: 8px;
            height: 3em;
            width: 10em;
        }
        .stRadio > div {
            flex-direction: row;
        }
    </style>
""", unsafe_allow_html=True)

# Title and intro
st.title("👷 Geofenced Construction Worker Detection System")
st.subheader("Upload an image or video to detect construction workers using YOLOv8")

# Load model (ensure correct raw string for Windows path)
MODEL_PATH = "best.pt"
model = load_model(MODEL_PATH)

# File type choice
upload_type = st.radio("Choose Input Type", ["Image", "Video"], horizontal=True)

# Image input
if upload_type == "Image":
    image_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if image_file:
        image = Image.open(image_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        st.write("🔎 Running detection...")
        output_img, detections = predict_image(model, image)
        st.image(output_img, caption="Detected Result", use_column_width=True)
        st.write("### Detection Results")
        st.json(detections)
        st.success("✅ Detection complete.")

# Video input
else:
    video_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        st.video(tfile.name)
        st.write("🎞️ Processing video...")
        output_video_path = predict_video(model, tfile.name)
        if output_video_path:
            with open(output_video_path, "rb") as f:
                video_bytes = f.read()
                st.video(video_bytes)
            st.success("✅ Detection complete.")
        else:
            st.error("❌ Could not process the video.")

# Footer
st.markdown("---")
st.caption("GeoFenced Safety System © 2025 | Built with ❤️ using Streamlit")
