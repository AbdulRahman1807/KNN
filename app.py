import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Cancer Prediction (KNN)", layout="centered")

# Custom neon red & black theme
st.markdown(
    """
    <style>
    :root {
        --neon-red: #ff1744;
        --neon-red-soft: rgba(255, 23, 68, 0.6);
        --bg-dark: #050509;
        --bg-panel: rgba(10, 10, 15, 0.9);
        --text-main: #f5f5f5;
        --text-muted: #b0b0b0;
    }

    /* Overall app background */
    .stApp {
        background: radial-gradient(circle at top left, #2b000a 0, #050509 40%, #000000 100%);
        color: var(--text-main);
    }

    /* Center content in a translucent black card */
    .stApp > header {
        background: transparent;
    }

    .block-container {
        padding-top: 3rem;
        padding-bottom: 3rem;
        max-width: 900px;
    }

    .main-card {
        background: linear-gradient(135deg, rgba(5,5,10,0.92), rgba(0,0,0,0.9));
        border-radius: 18px;
        padding: 2.5rem 2.5rem 2rem 2.5rem;
        border: 1px solid rgba(255, 23, 68, 0.3);
        box-shadow:
            0 0 25px rgba(255, 23, 68, 0.25),
            0 0 80px rgba(0, 0, 0, 0.9);
        backdrop-filter: blur(16px);
    }

    /* Title styling */
    .neon-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        text-align: center;
        color: var(--neon-red);
        text-shadow:
            0 0 10px rgba(255, 23, 68, 0.9),
            0 0 25px rgba(255, 23, 68, 0.7),
            0 0 45px rgba(255, 23, 68, 0.4);
        margin-bottom: 0.25rem;
    }

    .neon-subtitle {
        text-align: center;
        color: var(--text-muted);
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }

    /* Label text */
    label, .stMarkdown, .stRadio, .stSelectbox, .stSlider {
        color: var(--text-main) !important;
    }

    /* Generic input styling */
    input, textarea, select {
        background-color: rgba(0, 0, 0, 0.8) !important;
        color: var(--text-main) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    input:focus, textarea:focus, select:focus {
        outline: none !important;
        border-color: var(--neon-red) !important;
        box-shadow:
            0 0 8px rgba(255, 23, 68, 0.7),
            0 0 25px rgba(255, 23, 68, 0.5) !important;
    }

    /* Streamlit specific containers for inputs */
    .stTextInput input, .stNumberInput input {
        background-color: rgba(0, 0, 0, 0.8) !important;
        color: var(--text-main) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    .stTextInput input:focus, .stNumberInput input:focus {
        outline: none !important;
        border-color: var(--neon-red) !important;
        box-shadow:
            0 0 8px rgba(255, 23, 68, 0.7),
            0 0 25px rgba(255, 23, 68, 0.5) !important;
    }

    /* Select boxes (Streamlit / baseweb) */
    [data-baseweb="select"] > div {
        background-color: rgba(0, 0, 0, 0.8) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        box-shadow: none !important;
    }

    [data-baseweb="select"] > div:focus-within {
        border-color: var(--neon-red) !important;
        box-shadow:
            0 0 8px rgba(255, 23, 68, 0.7),
            0 0 25px rgba(255, 23, 68, 0.5) !important;
    }

    /* Slider styling */
    .stSlider > div[data-baseweb="slider"] {
        color: var(--neon-red) !important;
    }

    .stSlider [role="slider"] {
        background: var(--neon-red) !important;
        box-shadow:
            0 0 10px rgba(255, 23, 68, 0.9),
            0 0 25px rgba(255, 23, 68, 0.7) !important;
    }

    .stSlider [data-baseweb="slider"] > div:nth-child(2) {
        background: linear-gradient(
            90deg,
            rgba(255, 23, 68, 0.9),
            rgba(255, 23, 68, 0.3)
        ) !important;
    }

    /* Slider value tooltip: rounded & smooth */
    .stSlider [data-baseweb="popover"] {
        transition: opacity 0.18s ease-out, transform 0.18s ease-out;
    }

    .stSlider [data-baseweb="popover"] > div {
        border-radius: 10px !important;
        background: rgba(5, 5, 12, 0.96) !important;
        border: 1px solid rgba(255, 23, 68, 0.7) !important;
        box-shadow:
            0 0 10px rgba(255, 23, 68, 0.7),
            0 0 26px rgba(255, 23, 68, 0.45) !important;
        transition: all 0.18s ease-out;
    }

    /* Predict button */
    .stButton > button {
        width: 100%;
        border-radius: 999px;
        border: 1px solid rgba(255, 23, 68, 0.8);
        background: radial-gradient(circle at 20% -20%, rgba(255, 23, 68, 0.35), rgba(0, 0, 0, 0.95));
        color: var(--text-main);
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        box-shadow:
            0 0 12px rgba(255, 23, 68, 0.7),
            0 0 35px rgba(255, 23, 68, 0.4);
        transition: all 0.18s ease-out;
    }

    .stButton > button:hover {
        transform: translateY(-1px) scale(1.01);
        box-shadow:
            0 0 18px rgba(255, 23, 68, 0.9),
            0 0 45px rgba(255, 23, 68, 0.65);
        border-color: #ff2953;
    }

    .stButton > button:active {
        transform: translateY(0) scale(0.99);
        box-shadow:
            0 0 10px rgba(255, 23, 68, 0.8),
            0 0 28px rgba(255, 23, 68, 0.55);
    }

    /* Messages (success / error) */
    .stAlert {
        background-color: rgba(0, 0, 0, 0.85) !important;
        border-radius: 14px !important;
        border-width: 1px !important;
    }

    .stAlert [data-baseweb="tag"] {
        background: rgba(0, 0, 0, 0.8) !important;
    }

    /* Custom risk result boxes */
    .risk-box {
        margin-top: 1.6rem;
        padding: 1.25rem 1.5rem;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.06);
        background: linear-gradient(135deg, rgba(5,5,12,0.96), rgba(0,0,0,0.92));
        backdrop-filter: blur(14px);
        display: flex;
        align-items: center;
        gap: 0.9rem;
        font-weight: 500;
    }

    .risk-icon {
        font-size: 1.5rem;
    }

    .risk-text-main {
        color: var(--text-main);
        font-size: 1.02rem;
    }

    .risk-text-sub {
        color: var(--text-muted);
        font-size: 0.9rem;
        margin-top: 0.2rem;
    }

    .risk-high {
        border-color: rgba(255, 23, 68, 0.9);
        box-shadow:
            0 0 18px rgba(255, 23, 68, 0.9),
            0 0 48px rgba(255, 23, 68, 0.7);
    }

    .risk-low {
        border-color: #1de9b6;
        box-shadow:
            0 0 16px rgba(29, 233, 182, 0.75),
            0 0 42px rgba(29, 233, 182, 0.55);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-card">
        <div class="neon-title">🧬 Cancer Prediction (KNN)</div>
        <div class="neon-subtitle">
            Enter patient details below. The model will estimate the cancer risk using a trained KNN classifier.
        </div>
    """,
    unsafe_allow_html=True,
)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


def yes_no_input(label: str) -> int:
    """Render a Yes/No select and return 0/1 internally."""
    choice = st.selectbox(label, ["No", "Yes"])
    return 1 if choice == "Yes" else 0


# Two-column layout for inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0, max_value=120)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0)
    genetic_risk = yes_no_input("Genetic Risk?")
    alcohol_intake = st.slider("Alcohol Intake Level", 0, 10)

with col2:
    gender = yes_no_input("Is the patient male?")
    smoking = yes_no_input("Smoking?")
    physical_activity = st.slider("Physical Activity Level", 0, 10)
    cancer_history = yes_no_input("Family Cancer History?")

st.markdown("</div>", unsafe_allow_html=True)

# Predict button
if st.button("Predict"):
    input_data = np.array(
        [
            [
                age,
                gender,
                bmi,
                smoking,
                genetic_risk,
                physical_activity,
                alcohol_intake,
                cancer_history,
            ]
        ]
    )

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.markdown(
            """
            <div class="risk-box risk-high">
                <div class="risk-icon">⚠️</div>
                <div>
                    <div class="risk-text-main">High Cancer Risk</div>
                    <div class="risk-text-sub">
                        The model suggests a high risk. Please consult a medical professional for further evaluation.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="risk-box risk-low">
                <div class="risk-icon">✅</div>
                <div>
                    <div class="risk-text-main">Low Cancer Risk</div>
                    <div class="risk-text-sub">
                        The estimated risk is low. Continue regular screenings and healthy lifestyle habits.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )