import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Performance Prediction")
st.write("Enter student academic and lifestyle information to estimate final performance.")

model_dir = Path(".")
score_model = joblib.load(model_dir / "score_model.joblib")
pass_model = joblib.load(model_dir / "pass_model.joblib")

study = st.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
attendance = st.slider("Attendance (%)", 0.0, 100.0, 75.0, 1.0)
previous = st.slider("Previous exam score", 0.0, 100.0, 60.0, 1.0)
assignment = st.slider("Assignment score", 0.0, 100.0, 70.0, 1.0)
sleep = st.slider("Sleep hours", 0.0, 12.0, 7.0, 0.5)
internet = st.selectbox("Internet access", ["Yes", "No"])
extra = st.selectbox("Extracurricular activity", ["Yes", "No"])

if st.button("Predict Performance"):
    row = pd.DataFrame([{
        "study_hours_per_day": study,
        "attendance_percent": attendance,
        "previous_exam_score": previous,
        "assignment_score": assignment,
        "sleep_hours": sleep,
        "internet_access": 1 if internet == "Yes" else 0,
        "extracurricular_activity": 1 if extra == "Yes" else 0
    }])

    score = float(score_model.predict(row)[0])
    passed = int(pass_model.predict(row)[0])

    st.subheader(f"Predicted final score: {score:.1f}/100")
    if passed:
        st.success("Prediction: PASS")
    else:
        st.error("Prediction: AT RISK / FAIL")

    st.caption("This application is for academic demonstration and should not be used for high-stakes decisions.")
