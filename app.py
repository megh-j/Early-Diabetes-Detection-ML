import streamlit as st
import pandas as pd
import joblib

# --- Page Config ---
st.set_page_config(
    page_title="Early Diabetes Detection AI",
    page_icon="🩺",
    layout="centered",
)

# --- Custom Glassmorphism & Card Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .vital-card {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-left: 4px solid var(--accent);
        border-radius: 12px;
        padding: 15px 16px;
        margin-bottom: 14px;
        transition: transform 0.18s ease, background 0.18s ease;
    }
    .vital-card:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.06);
    }
    .vital-title {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--accent);
        margin-bottom: 6px;
    }
    .vital-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .vital-unit {
        font-size: 0.82rem;
        font-weight: 400;
        color: #94a3b8;
        margin-left: 4px;
    }
    .vital-hint {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: 6px;
    }

    .result-box {
        border-radius: 14px;
        padding: 20px 24px;
        margin: 14px 0 10px 0;
        border: 1px solid var(--res-border);
        background: var(--res-bg);
    }
    .result-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--res-color);
        margin: 0 0 6px 0;
    }
    .result-sub {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Model & Scaler ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("diabetes_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

# --- Patient Presets ---
presets = {
    "Healthy Baseline": {
        "pregnancies": 1, "glucose": 92, "bp": 70, "skin": 20,
        "insulin": 79, "bmi": 22.5, "dpf": 0.25, "age": 26,
    },
    "Borderline / Pre-Diabetic": {
        "pregnancies": 2, "glucose": 132, "bp": 78, "skin": 28,
        "insulin": 130, "bmi": 29.4, "dpf": 0.52, "age": 38,
    },
    "High-Risk Profile": {
        "pregnancies": 6, "glucose": 178, "bp": 88, "skin": 36,
        "insulin": 220, "bmi": 36.8, "dpf": 0.85, "age": 52,
    },
}

# Initialize session state
if "glucose" not in st.session_state:
    for k, v in presets["Healthy Baseline"].items():
        st.session_state[k] = v

# --- Header ---
st.title("🩺 Early Diabetes Detection AI")
st.caption("Clinical risk screening powered by a Random Forest classifier trained on the Pima Indians Diabetes dataset.")

# --- Quick-Select Presets ---
st.markdown("**Load a sample patient profile:**")
p_cols = st.columns(len(presets))
for col, (label, vals) in zip(p_cols, presets.items()):
    if col.button(label, use_container_width=True):
        for k, v in vals.items():
            st.session_state[k] = v

# --- Sidebar Sliders ---
st.sidebar.header("⚙️ Adjust Patient Vitals")
pregnancies = st.sidebar.slider("Pregnancies", 0, 20, key="pregnancies")
glucose = st.sidebar.slider("Glucose (mg/dL)", 50, 250, key="glucose")
bp = st.sidebar.slider("Blood Pressure (mm Hg)", 40, 140, key="bp")
skin = st.sidebar.slider("Skin Thickness (mm)", 5, 100, key="skin")
insulin = st.sidebar.slider("Insulin (µU/mL)", 14, 900, key="insulin")
bmi = st.sidebar.slider("BMI (kg/m²)", 10.0, 70.0, step=0.1, key="bmi")
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.05, 2.50, step=0.01, key="dpf")
age = st.sidebar.slider("Age (years)", 21, 100, key="age")

# --- Color-Coded Patient Vitals Grid (2x4) ---
st.subheader("Current Patient Profile")

vital_cards = [
    ("Glucose", glucose, "mg/dL", "#38bdf8", "Normal fasting: 70 – 99"),
    ("BMI", f"{bmi:.1f}", "kg/m²", "#a78bfa", "Normal: 18.5 – 24.9"),
    ("Blood Pressure", bp, "mm Hg", "#f472b6", "Normal diastolic: < 80"),
    ("Insulin", insulin, "µU/mL", "#34d399", "Normal 2-hr: 16 – 166"),
    ("Age", age, "yrs", "#fbbf24", "Risk rises after 45"),
    ("Pedigree (DPF)", f"{dpf:.2f}", "", "#fb923c", "Genetic risk score"),
    ("Skin Thickness", skin, "mm", "#2dd4bf", "Triceps fold: 10 – 40"),
    ("Pregnancies", pregnancies, "", "#818cf8", "Gestational history"),
]

row1 = st.columns(4)
row2 = st.columns(4)
for col, (title, val, unit, color, hint) in zip(row1 + row2, vital_cards):
    col.markdown(f"""
    <div class="vital-card" style="--accent: {color};">
        <div class="vital-title">{title}</div>
        <div class="vital-value">{val}<span class="vital-unit">{unit}</span></div>
        <div class="vital-hint">{hint}</div>
    </div>
    """, unsafe_allow_html=True)

# --- Prediction ---
input_data = pd.DataFrame([{
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": bp,
    "SkinThickness": skin,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": dpf,
    "Age": age,
}])

if st.button("Analyze Diabetes Risk", type="primary", use_container_width=True):
    try:
        model, scaler = load_artifacts()
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0][1]

        # Highlight primary clinical drivers
        drivers = []
        if glucose >= 126:
            drivers.append("elevated glucose")
        if bmi >= 30.0:
            drivers.append("high BMI")
        if age >= 45:
            drivers.append("age factor")
        driver_note = (
            f"Key contributing factors: {', '.join(drivers)}."
            if drivers
            else "Vitals fall largely within standard reference ranges."
        )

        if prob >= 0.60:
            st.markdown(f"""
            <div class="result-box" style="--res-color:#f87171; --res-border:rgba(248,113,113,0.45); --res-bg:rgba(248,113,113,0.09);">
                <div class="result-title">⚠️ High Risk of Diabetes Detected</div>
                <div class="result-sub">Predicted Risk Probability: <b>{prob:.1%}</b> — {driver_note}</div>
            </div>
            """, unsafe_allow_html=True)
        elif prob >= 0.35:
            st.markdown(f"""
            <div class="result-box" style="--res-color:#fbbf24; --res-border:rgba(251,191,36,0.45); --res-bg:rgba(251,191,36,0.09);">
                <div class="result-title">⚡ Moderate / Borderline Risk</div>
                <div class="result-sub">Predicted Risk Probability: <b>{prob:.1%}</b> — {driver_note}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box" style="--res-color:#34d399; --res-border:rgba(52,211,153,0.45); --res-bg:rgba(52,211,153,0.09);">
                <div class="result-title">✅ Low Risk of Diabetes</div>
                <div class="result-sub">Predicted Risk Probability: <b>{prob:.1%}</b> — {driver_note}</div>
            </div>
            """, unsafe_allow_html=True)

        st.progress(float(prob))

    except FileNotFoundError:
        st.error("Model files (`diabetes_model.pkl` / `scaler.pkl`) not found. Run `model_training.py` first.")
