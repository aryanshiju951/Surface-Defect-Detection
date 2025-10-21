import streamlit as st
from PIL import Image
from ultralytics import YOLO
import numpy as np
import cv2
import tempfile
import os
from io import BytesIO

# Page setup
st.set_page_config(page_title="Defect Detection App",layout="wide")
st.title("Surface Defect Detection using YOLOv8n")
st.write("Upload an image 📷")

# Load model
@st.cache_resource
def load_model():
    model_path=os.path.join("runs","trained_model_fixed","weights","best.pt")
    model=YOLO(model_path)
    return model

model=load_model()

uploaded_file=st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])
capture_image=st.camera_input("📸 Take a Picture")

image_source=uploaded_file if uploaded_file else capture_image

if image_source:
    # Reads and converts to OpenCV format
    image=Image.open(image_source).convert("RGB")
    image_array=np.array(image)

    st.image(image_array,caption="Uploaded Image")

    # Run YOLO prediction
    @st.cache_data
    def detect(image_array):
        return model.predict(image_array,conf=0.25)

    with st.spinner("Detecting defects..."):
        results=detect(image_array)

    
    # Displays Results 
    result_img=results[0].plot(line_width=2,font_size=1,font="Arial")  # Draw bounding boxes
    st.image(result_img,caption="Detection Results")

    # Download Image
    result_pil=Image.fromarray(result_img)
    buf=BytesIO()
    result_pil.save(buf,format="PNG")
    byte_im=buf.getvalue()
    

    st.download_button(
        label="💾 Download Result Image",
        data=byte_im,
        file_name="detection_result.png",
        mime="image/png"
    )

    # Show Detection Summary
    st.subheader("📊 Detected Objects")
    boxes=results[0].boxes
    if boxes:
        for i,box in enumerate(boxes):
            cls_name=model.names[int(box.cls)]
            conf=float(box.conf)
            st.write(f"**{i+1}.{cls_name}** - Confidence: {conf:.2f}")
    else:
        st.write("No Defects Detected.")

st.markdown("---")
st.markdown(
    '<div style="text-align:center;">Demo App</div>',
    unsafe_allow_html=True
)