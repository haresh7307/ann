import streamlit as st
import tensorflow as tf
import numpy as np
import pickle

import os

st.set_page_config(
    page_title="AeroDiag: Cellular Malignancy Analyzer",
    page_icon="🧬",
    layout="wide",
)

# Load Custom CSS for Premium Design (Dark Mode Glassmorphism)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(18, 16, 31) 0%, rgb(31, 29, 56) 90%);
        color: #e0e0ff;
    }
    
    .header-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        text-align: center;
    }
    
    .title-gradient {
        background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.2rem;
        font-weight: 300;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
    
    .predict-btn {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 0.8rem 2rem !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    .predict-btn:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    }
    
    .result-box {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-top: 1.5rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# App Header
st.markdown("""
    <div class='header-container'>
        <div class='title-gradient'>🧬 AeroDiag: Cellular Malignancy Analyzer</div>
        <div class='subtitle'>Artificial Neural Network Diagnostic Predictor for Breast Cancer Detection</div>
    </div>
""", unsafe_allow_html=True)

# Load resources
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(os.path.join(BASE_DIR, 'ann_model.keras'))
    with open(os.path.join(BASE_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Error loading model or scaler: {e}. Please ensure you ran the Jupyter Notebook first.")
    st.stop()

# Layout
col1, col2 = st.columns([2, 1])

# Presets for ease of testing
with col2:
    st.markdown("<div class='card'><h4>🧪 Quick Test Presets</h4>", unsafe_allow_html=True)
    preset = st.radio("Choose a diagnostic scenario to auto-fill inputs:", 
                      ("Manual", "Malignant Case (Sample)", "Benign Case (Sample)"))
    
    if preset == "Malignant Case (Sample)":
        mean_radius = 17.99
        mean_texture = 10.38
        mean_perimeter = 122.8
        mean_area = 1001.0
        mean_smoothness = 0.1184
        mean_compactness = 0.2776
        mean_concavity = 0.3001
        mean_concave_points = 0.1471
    elif preset == "Benign Case (Sample)":
        mean_radius = 13.54
        mean_texture = 14.36
        mean_perimeter = 87.46
        mean_area = 566.3
        mean_smoothness = 0.09779
        mean_compactness = 0.08129
        mean_concavity = 0.06664
        mean_concave_points = 0.04781
    else:
        mean_radius = 14.12
        mean_texture = 19.28
        mean_perimeter = 91.96
        mean_area = 654.8
        mean_smoothness = 0.096
        mean_compactness = 0.104
        mean_concavity = 0.088
        mean_concave_points = 0.048
    st.markdown("</div>", unsafe_allow_html=True)

with col1:
    st.markdown("<div class='card'><h4>📊 Tissue Feature Inputs</h4>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["📏 Geometry (Mean)", "📐 Detail & Complex Features"])
    
    with tab1:
        c1, c2 = st.columns(2)
        radius = c1.slider("Mean Radius", 6.0, 30.0, float(mean_radius), step=0.1)
        perimeter = c2.slider("Mean Perimeter", 40.0, 200.0, float(mean_perimeter), step=0.1)
        area = c1.slider("Mean Area", 100.0, 2500.0, float(mean_area), step=1.0)
        texture = c2.slider("Mean Texture", 9.0, 40.0, float(mean_texture), step=0.1)
        
    with tab2:
        c3, c4 = st.columns(2)
        smoothness = c3.slider("Mean Smoothness", 0.05, 0.2, float(mean_smoothness), step=0.001)
        compactness = c4.slider("Mean Compactness", 0.01, 0.4, float(mean_compactness), step=0.001)
        concavity = c3.slider("Mean Concavity", 0.0, 0.5, float(mean_concavity), step=0.001)
        concave_points = c4.slider("Mean Concave Points", 0.0, 0.2, float(mean_concave_points), step=0.001)
    
    st.markdown("</div>", unsafe_allow_html=True)

# Build feature array (30 features required by sklearn model, pad remainder with mean values)
features = np.zeros(30)
features[0] = radius
features[1] = texture
features[2] = perimeter
features[3] = area
features[4] = smoothness
features[5] = compactness
features[6] = concavity
features[7] = concave_points

# Predict
with col2:
    if st.button("🧬 Analyze Sample", use_container_width=True):
        scaled_features = scaler.transform(features.reshape(1, -1))
        prob = model.predict(scaled_features)[0][0]
        malignant_prob = 1.0 - prob
        
        st.markdown("<hr style='border-color: rgba(255,255,255,0.05)'>", unsafe_allow_html=True)
        
        if malignant_prob > 0.5:
            st.markdown(f"""
                <div class='result-box' style='background: linear-gradient(135deg, rgba(244,63,94,0.1) 0%, rgba(244,63,94,0.2) 100%); border: 1px solid #f43f5e; color: #fda4af;'>
                    <h3 style='margin:0; color:#f43f5e;'>⚠️ Malignant Detected</h3>
                    <p style='margin:10px 0 0 0; font-size:1.1rem;'>Malignancy Probability: {malignant_prob:.2%}</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class='result-box' style='background: linear-gradient(135deg, rgba(16,185,129,0.1) 0%, rgba(16,185,129,0.2) 100%); border: 1px solid #10b981; color: #a7f3d0;'>
                    <h3 style='margin:0; color:#10b981;'>✅ Benign / Healthy</h3>
                    <p style='margin:10px 0 0 0; font-size:1.1rem;'>Malignancy Probability: {malignant_prob:.2%}</p>
                </div>
            """, unsafe_allow_html=True)
