import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ----------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="CardioCheck | Heart Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Load model artifacts
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("knn_heart_model.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    expected_columns = joblib.load("heart_columns.pkl")
    return model, scaler, expected_columns

model, scaler, expected_columns = load_artifacts()

# ----------------------------------------------------------------------------
# Custom CSS — this is what makes it feel premium
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* App background */
    .stApp {
        background: linear-gradient(180deg, #0f1117 0%, #161a23 100%);
        color: #e6e8ec;
    }

    /* Hide default streamlit chrome */
    #MainMenu, footer, header {visibility: hidden;}

    /* ======================= PREMIUM HERO ======================= */
    .hero {
        position: relative;
        padding: 2.6rem 2.4rem;
        border-radius: 24px;
        overflow: hidden;
        margin-bottom: 2rem;
        background:
            radial-gradient(circle at 15% 20%, rgba(255,138,92,0.35), transparent 45%),
            radial-gradient(circle at 85% 0%, rgba(255,92,122,0.35), transparent 50%),
            linear-gradient(135deg, #ff5c7a 0%, #ff8a5c 100%);
        box-shadow:
            0 20px 60px rgba(255, 92, 122, 0.28),
            0 0 0 1px rgba(255,255,255,0.12) inset;
        isolation: isolate;
    }

    /* faint noise/grid texture overlay for depth */
    .hero::before {
        content: "";
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(rgba(255,255,255,0.06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,0.06) 1px, transparent 1px);
        background-size: 26px 26px;
        opacity: 0.5;
        z-index: 0;
    }

    /* soft rotating glow accent */
    .hero::after {
        content: "";
        position: absolute;
        top: -60%;
        right: -20%;
        width: 420px;
        height: 420px;
        background: radial-gradient(circle, rgba(255,255,255,0.28), transparent 65%);
        z-index: 0;
        animation: heroDrift 9s ease-in-out infinite;
    }
    @keyframes heroDrift {
        0%, 100% { transform: translate(0, 0) scale(1); }
        50% { transform: translate(-30px, 30px) scale(1.15); }
    }

    .hero-content {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
    }

    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.35);
        backdrop-filter: blur(6px);
        color: white;
        padding: 6px 14px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }
    .hero-badge .pulse {
        width: 7px; height: 7px; border-radius: 50%;
        background: #ffffff;
        box-shadow: 0 0 0 0 rgba(255,255,255,0.7);
        animation: pulseDot 1.6s infinite;
    }
    @keyframes pulseDot {
        0% { box-shadow: 0 0 0 0 rgba(255,255,255,0.55); }
        70% { box-shadow: 0 0 0 8px rgba(255,255,255,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,255,255,0); }
    }

    .hero h1 {
        color: white;
        font-weight: 900;
        font-size: 2.5rem;
        margin: 0;
        letter-spacing: -1px;
        line-height: 1.08;
        text-shadow: 0 4px 24px rgba(0,0,0,0.15);
    }
    .hero h1 .accent {
        background: linear-gradient(90deg, #ffffff, #ffe8df);
        -webkit-background-clip: text;
        background-clip: text;
    }
    .hero p {
        color: rgba(255,255,255,0.92);
        margin-top: 0.7rem;
        font-size: 1.05rem;
        font-weight: 400;
        max-width: 46ch;
        line-height: 1.5;
    }

    /* animated heartbeat monitor line, right side of hero */
    .hero-ecg {
        position: relative;
        z-index: 1;
        flex-shrink: 0;
        width: 190px;
        height: 90px;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 16px;
        backdrop-filter: blur(6px);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 0.6rem;
    }
    .hero-ecg svg { width: 100%; height: 100%; }
    .hero-ecg-label {
        position: absolute;
        bottom: 8px;
        left: 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        color: rgba(255,255,255,0.75);
        letter-spacing: 0.5px;
    }
    /* ==================== END PREMIUM HERO ==================== */

    /* Section card */
    .card {
        background: #1a1e28;
        border: 1px solid #2a2f3d;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .card h3 {
        margin-top: 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: #ff8a5c;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Metric-style result cards */
    .result-card {
        border-radius: 18px;
        padding: 1.8rem;
        text-align: center;
        margin-top: 1rem;
    }
    .result-high {
        background: linear-gradient(135deg, #3a1220, #59162a);
        border: 1px solid #ff5c7a;
    }
    .result-low {
        background: linear-gradient(135deg, #0f2f24, #123a2c);
        border: 1px solid #3ddc97;
    }
    .result-title {
        font-size: 1.5rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .result-sub {
        font-size: 0.95rem;
        opacity: 0.85;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #ff5c7a, #ff8a5c);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.4rem;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: 0 6px 20px rgba(255, 92, 122, 0.35);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 28px rgba(255, 92, 122, 0.45);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #12151c;
        border-right: 1px solid #232733;
    }

    /* Inputs */
    .stSlider, .stSelectbox, .stNumberInput {
        margin-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Hero header — premium version
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-content">
        <div>
            <div class="hero-badge"><span class="pulse"></span> AI Model Online</div>
            <h1>❤️ Cardio<span class="accent">Check</span></h1>
            <p>AI-powered heart disease risk assessment. Enter your health details below for an instant, personalized risk estimate.</p>
        </div>
        <div class="hero-ecg">
            <svg viewBox="0 0 200 90" preserveAspectRatio="none">
                <polyline points="0,45 20,45 26,20 32,70 38,10 44,45 70,45 76,20 82,70 88,10 94,45 120,45 126,20 132,70 138,10 144,45 170,45 176,20 182,70 188,10 194,45 200,45"
                    fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"
                    stroke-dasharray="600" stroke-dashoffset="600">
                    <animate attributeName="stroke-dashoffset" values="600;0;0;600" keyTimes="0;0.5;0.5;1" dur="3s" repeatCount="indefinite" />
                </polyline>
            </svg>
            <div class="hero-ecg-label">LIVE</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar — quick info / disclaimer
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.write(
        "This tool uses a K-Nearest Neighbors model trained on clinical heart "
        "health data to estimate your risk of heart disease."
    )
    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.caption(
        "This is a machine learning demo, not a medical diagnosis. "
        "Always consult a certified physician for real health concerns."
    )
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit")

# ----------------------------------------------------------------------------
# Input form — organized into cards/columns
# ----------------------------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="card"><h3>Personal</h3>', unsafe_allow_html=True)
    age = st.slider("Age", 18, 100, 40)
    sex = st.selectbox("Sex", ["M", "F"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card"><h3>Clinical</h3>', unsafe_allow_html=True)
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="card"><h3>Exercise</h3>', unsafe_allow_html=True)
    max_hr = st.slider("Max Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
    oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")
predict_clicked = st.button("🔍  Analyze My Risk")

# ----------------------------------------------------------------------------
# Prediction logic
# ----------------------------------------------------------------------------
if predict_clicked:
    with st.spinner("Analyzing your health profile..."):
        raw_input = {
            'Age': age,
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'FastingBS': fasting_bs,
            'MaxHR': max_hr,
            'Oldpeak': oldpeak,
            'Sex_' + sex: 1,
            'ChestPainType_' + chest_pain: 1,
            'RestingECG_' + resting_ecg: 1,
            'ExerciseAngina_' + exercise_angina: 1,
            'ST_Slope_' + st_slope: 1
        }

        input_df = pd.DataFrame([raw_input])

        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[expected_columns]
        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)[0]

        # Try to get a probability/confidence if the model supports it
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(scaled_input)[0]
            confidence = proba[int(prediction)] * 100

    st.write("")
    result_col, gauge_col = st.columns([1, 1])

    with result_col:
        if prediction == 1:
            st.markdown(f"""
            <div class="result-card result-high">
                <div class="result-title">⚠️ High Risk Detected</div>
                <div class="result-sub">
                    The model predicts an elevated likelihood of heart disease based on the details provided.
                    {"Confidence: " + f"{confidence:.1f}%" if confidence else ""}
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("")
            st.warning("👉 Consider consulting a cardiologist for a thorough checkup and further tests.")
        else:
            st.markdown(f"""
            <div class="result-card result-low">
                <div class="result-title">✅ Low Risk</div>
                <div class="result-sub">
                    The model predicts a low likelihood of heart disease based on the details provided.
                    {"Confidence: " + f"{confidence:.1f}%" if confidence else ""}
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("")
            st.success("👉 Keep up the healthy habits — regular checkups are still recommended.")

    with gauge_col:
        gauge_value = confidence if (confidence and prediction == 1) else (100 - confidence if confidence else (80 if prediction == 1 else 20))
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=gauge_value,
            title={'text': "Estimated Risk Score", 'font': {'color': '#e6e8ec', 'size': 16}},
            number={'suffix': "%", 'font': {'color': '#e6e8ec'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#e6e8ec'},
                'bar': {'color': "#ff5c7a" if prediction == 1 else "#3ddc97"},
                'bgcolor': "#1a1e28",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 40], 'color': '#123a2c'},
                    {'range': [40, 70], 'color': '#3a2f12'},
                    {'range': [70, 100], 'color': '#3a1220'},
                ],
            }
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#e6e8ec"},
            height=280,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Quick summary table
    with st.expander("📋 View Full Input Summary"):
        summary_df = pd.DataFrame({
            "Field": ["Age", "Sex", "Chest Pain", "Resting BP", "Cholesterol",
                      "Fasting BS > 120", "Resting ECG", "Max HR",
                      "Exercise Angina", "Oldpeak", "ST Slope"],
            "Value": [age, sex, chest_pain, resting_bp, cholesterol,
                      fasting_bs, resting_ecg, max_hr,
                      exercise_angina, oldpeak, st_slope]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)