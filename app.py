import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import io
import os
import pandas as pd
from tensorflow.keras.applications.efficientnet import preprocess_input

# ----- Start of model download block -----
import os
import requests
from pathlib import Path
import streamlit as st

MODEL_PATH = "effnet.keras"

# Read secret (works on cloud)
DOWNLOAD_URL = st.secrets.get("DOWNLOAD_MODEL_URL", "")

# Debug only (optional):
st.write("🔒 DOWNLOAD_MODEL_URL present:", bool(DOWNLOAD_URL))

def download_file(url, target_path):
    target_path = Path(target_path)
    if target_path.exists():
        return
    if not url:
        raise ValueError("No DOWNLOAD_MODEL_URL provided")
    
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = str(target_path) + ".part"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        Path(tmp).rename(target_path)

# Try to download if model not present
if not os.path.exists(MODEL_PATH):
    if DOWNLOAD_URL:
        st.info("Model file not found. Downloading model now...")
        with st.spinner("Downloading model..."):
            try:
                download_file(DOWNLOAD_URL, MODEL_PATH)
                st.success("Model downloaded successfully!")
            except Exception as e:
                st.error(f"❌ Failed to download model: {e}")
                st.stop()
    else:
        st.error("❌ Model file missing AND no DOWNLOAD_MODEL_URL set in Secrets.")
        st.stop()

# ----- End of model download block -----


# Page settings
st.set_page_config(page_title="Brain Tumour Classifier", layout="centered")

# Model + preprocessing config
IMAGE_SIZE = 150
LABELS = ['glioma_tumor', 'no_tumor', 'meningioma_tumor', 'pituitary_tumor']
MODEL_PATH = "effnet.keras"

# Confidence thresholds for each class (adjust based on your needs)
CONFIDENCE_THRESHOLDS = {
    'glioma_tumor': 0.6,      # Higher threshold for difficult classes
    'pituitary_tumor': 0.6,
    'meningioma_tumor': 0.4,
    'no_tumor': 0.4
}

@st.cache_resource
def load_model(path):
    try:
        model = tf.keras.models.load_model(path)
        st.success("✅ Model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

def preprocess_image(image):
    """
    Enhanced preprocessing with data augmentation techniques
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize to match training
    img = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert to array
    arr = np.array(img).astype(np.float32)
    
    # Apply EfficientNet preprocessing
    arr = preprocess_input(arr)
    
    return np.expand_dims(arr, axis=0)

def ensemble_prediction(model, image, n_predictions=5):
    """
    Make multiple predictions with slight variations (like test-time augmentation)
    """
    predictions = []
    original_arr = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)
    
    for i in range(n_predictions):
        if i == 0:
            # Original image
            arr = original_arr.copy()
        else:
            # Slight variations (rotation, brightness)
            arr = original_arr.copy()
            if i % 2 == 0:
                # Small rotation
                from scipy import ndimage
                angle = np.random.uniform(-5, 5)
                arr = ndimage.rotate(arr, angle, reshape=False)
            else:
                # Small brightness adjustment
                factor = np.random.uniform(0.9, 1.1)
                arr = np.clip(arr * factor, 0, 255)
        
        # Preprocess
        arr_processed = preprocess_input(arr)
        arr_processed = np.expand_dims(arr_processed, axis=0)
        
        # Predict
        pred = model.predict(arr_processed, verbose=0)[0]
        predictions.append(pred)
    
    # Average predictions
    avg_prediction = np.mean(predictions, axis=0)
    return avg_prediction

# Load model
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file '{MODEL_PATH}' not found!")
    st.stop()

model = load_model(MODEL_PATH)
if model is None:
    st.stop()

st.title("🧠 Brain Tumour Classification App")
st.write("Upload an MRI image below to predict tumour type.")

uploaded_file = st.file_uploader("Upload MRI Image (JPG/PNG)", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    # Load and display image
    image = Image.open(io.BytesIO(uploaded_file.read()))
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Preprocessing option
    use_ensemble = st.checkbox("Use enhanced prediction (recommended for difficult cases)", value=True)
    
    # Predict
    with st.spinner("🔍 Analyzing MRI image..."):
        try:
            if use_ensemble:
                preds = ensemble_prediction(model, image)
                st.info("🔧 Using enhanced prediction with test-time variations")
            else:
                processed_image = preprocess_image(image)
                preds = model.predict(processed_image, verbose=0)[0]
            
            # Get top prediction
            predicted_idx = int(np.argmax(preds))
            predicted_label = LABELS[predicted_idx]
            confidence = preds[predicted_idx]
            
            # Apply confidence threshold
            threshold = CONFIDENCE_THRESHOLDS[predicted_label]
            
            st.subheader("🩺 Prediction Result")
            
            if confidence < threshold:
                st.warning("⚠️ **Low Confidence Prediction**")
                st.write(f"**Most Likely:** `{predicted_label}` (Confidence: {confidence:.2%})")
                st.write(f"*Note: Confidence below threshold ({threshold:.0%}) - consider medical consultation*")
            else:
                if predicted_label == 'no_tumor':
                    st.success(f"✅ **Tumour Type:** `{predicted_label}`")
                else:
                    st.warning(f"⚠️ **Tumour Type:** `{predicted_label}`")
                st.write(f"**Confidence:** {confidence:.2%}")
            
            # Detailed probabilities
            st.subheader("📊 Detailed Probabilities")
            df = pd.DataFrame({
                "Tumour Type": LABELS,
                "Probability": [float(p) for p in preds],
                "Threshold": [CONFIDENCE_THRESHOLDS[label] for label in LABELS]
            }).sort_values(by="Probability", ascending=False)
            
            # Color coding based on thresholds
            def highlight_rows(row):
                if row['Probability'] >= row['Threshold']:
                    return ['background-color: #90EE90'] * len(row)  # Light green
                else:
                    return ['background-color: #FFB6C1'] * len(row)  # Light red
            
            styled_df = df.style.format({
                "Probability": "{:.4f}",
                "Threshold": "{:.2f}"
            }).apply(highlight_rows, axis=1)
            
            st.table(styled_df)
            
            # Additional analysis
            st.subheader("🔍 Analysis")
            max_prob = df['Probability'].max()
            second_max = df.nlargest(2, 'Probability')['Probability'].iloc[1]
            
            if max_prob - second_max < 0.2:
                st.info("🤔 **Close Call**: Top predictions are very close. Consider multiple opinions.")
            elif max_prob < 0.7:
                st.info("🔍 **Uncertain**: Model is not highly confident. Medical consultation recommended.")
            else:
                st.success("✅ **Clear Prediction**: Model shows high confidence in this result.")
                
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")

else:

    st.info("📁 Please upload an MRI image to begin.")
