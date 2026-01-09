import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io

# Page config
st.set_page_config(
    page_title="AI Image Classifier - Update-24 Tech",
    page_icon="🖼️",
    layout="centered"
)

# Custom CSS for branding
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #0A2540;
        color: white;
        text-align: center;
        padding: 12px;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

# Load pre-trained model (MobileNetV2)
@st.cache_resource
def load_model():
    return MobileNetV2(weights='imagenet')

model = load_model()

# Title
st.title("🖼️ AI Image Classifier")
st.markdown("**Upload any photo and see what the AI thinks it is!**")
st.markdown("Powered by MobileNetV2 (trained on 1,000+ object categories)")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess for model
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    with st.spinner("Classifying..."):
        preds = model.predict(img_array)
        decoded_preds = decode_predictions(preds, top=5)[0]

    # Show results
    st.success("Classification Results:")
    for i, (imagenet_id, name, score) in enumerate(decoded_preds):
        st.write(f"{i+1}. **{name.title()}** ({score*100:.2f}%)")

# Footer
st.markdown("""
    <div class="footer">
        Built by <strong>Update-24 Tech Services</strong> — Intelligent AI & Digital Solutions
    </div>
""", unsafe_allow_html=True)