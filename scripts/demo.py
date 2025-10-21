import streamlit as st
from PIL import Image
from ultralytics import YOLO
import numpy as np
import os
from io import BytesIO

# Page setup
st.set_page_config(page_title="Surface Defect Detection", layout="wide")

# App title and description
st.markdown("<h1 style='text-align: center;'>Surface Defect Detection using YOLOv8n</h1>",unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; font-size: 16px;'>
This app helps you detect surface defects in industrial images using a trained YOLOv8 model.<br>
Upload or capture an image, and the app will highlight any visible defects with bounding boxes and confidence scores.<br>
Perfect for quality inspection teams looking for fast, visual, and reliable defect analysis.
</div><br>
""",unsafe_allow_html=True)


# Sidebar for input
st.sidebar.header("📤 Input Options")
uploaded_file=st.sidebar.file_uploader("Upload an Image",type=["jpg", "jpeg", "png"])
capture_image=st.sidebar.camera_input("Take a Picture")

image_source=uploaded_file if uploaded_file else capture_image

# Load model
@st.cache_resource
def load_model():
    model_path=os.path.join("runs","trained_model_fixed","weights","best.pt")
    return YOLO(model_path)

model=load_model()

# Main layout
if image_source:
    image = Image.open(image_source).convert("RGB")
    image_array = np.array(image)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("📷 Original Image")
        st.image(image_array, use_column_width=True)

    # Run YOLO prediction
    @st.cache_data
    def detect(image_array):
        return model.predict(image_array, conf=0.25)

    with st.spinner("🔍 Detecting defects..."):
        results = detect(image_array)

    result_img = results[0].plot(line_width=2, font_size=1, font="Arial")
    result_pil = Image.fromarray(result_img)
    buf = BytesIO()
    result_pil.save(buf, format="PNG")
    byte_im = buf.getvalue()

    with col2:
        st.subheader("📌 Detection Results")
        st.image(result_img, use_column_width=True)
        st.download_button(
            label="💾 Download Result Image",
            data=byte_im,
            file_name="detection_result.png",
            mime="image/png"
        )

    # Detection Summary
    st.markdown("---")
    st.subheader("📊 Detection Summary")

    boxes = results[0].boxes
    if boxes:
        st.markdown("### 🧾 Summary of Detected Defects")
        for i, box in enumerate(boxes):
            cls_id = int(box.cls)
            cls_name = model.names[cls_id]
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0]) 

            st.markdown(f"""
            <div style="border:1px solid #ccc; padding:10px; border-radius:8px; margin-bottom:10px;">
                <h4 style="margin-bottom:5px;">🔹 Defect {i+1}: <span style="color:#d9534f;">{cls_name}</span></h4>
                <ul style="margin-top:0;">
                    <li><strong>Confidence:</strong> {conf:.2f}</li>
                    <li><strong>Location:</strong> Top-left ({x1}, {y1}) to Bottom-right ({x2}, {y2})</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("### ✅ No Defects Detected")
        st.info("The image appears to be free of surface defects based on the model's analysis.")

else:
    st.info("Please upload or capture an image to begin defect detection.")

# Footer
st.markdown("---")
st.markdown("<div style='text-align:center; font-size: 14px;'>Demo App • Powered by YOLOv8</div>", unsafe_allow_html=True)
