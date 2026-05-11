import streamlit as st
import joblib
import numpy as np
from PIL import Image
import os

# Load the model and class names
@st.cache_resource
def load_model():
    model = joblib.load('svc_pipeline.pkl')
    # class_names = joblib.load('class_names.pkl')
    return model # class_names

model = joblib.load('svc_pipeline.pkl')

# Function to preprocess the image
def preprocess_image(image):
    # Convert to RGB if not already
    image = image.convert('RGB')
    # Resize to match training size
    image = image.resize((156, 156))
    # Convert to array and flatten
    img_array = np.array(image).flatten()
    return img_array


class_names = ['Bacterial Pneumonia', 'Viral Pneumonia']
# Streamlit app
st.title("Viral vs Bacterial Pneumonia Classifier")
st.write("Upload a chest X-ray image to classify between viral and bacterial pneumonia")

uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded X-ray', use_container_width=True)
    
    # Preprocess and predict
    processed_image = preprocess_image(image)
    prediction = model.predict([processed_image])
    
    # Get class name and confidence
    predicted_class = class_names[prediction[0]]
    
    st.subheader("Prediction Result")
    st.write(f"**Classification:** {predicted_class}")
    
    # Add some medical disclaimer
    st.warning("""
    **Note:** This is an AI-based prediction tool and should not be used as a sole diagnostic method. 
    Always consult with a qualified healthcare professional for medical diagnosis.
    """)