import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path

# Load model & scaler
@st.cache_resource
def load_prediction_assets():
    project_dir = Path(__file__).resolve().parent
    with open(project_dir / "diabetes_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)
    with open(project_dir / "scaler.pkl", "rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler

model, scaler = load_prediction_assets()

st.set_page_config(
    page_title="Diabetes dashboard",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

# Store last user input
if "last_input" not in st.session_state:
    st.session_state.last_input = None

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("Diabetes ML app", icon=":material/monitor_heart:")
st.sidebar.caption("XGBoost-based diabetes prediction")

page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Predict", "About"],
)

# ---------------- DASHBOARD PAGE ---------------- #
if page == "Dashboard":

    st.title("Diabetes prediction dashboard", icon=":material/analytics:")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "XGBoost", border=True)
    col2.metric("Features", "8", border=True)
    if st.session_state.last_input is None:
        col3.metric("Status", "Waiting", border=True)
    else:
        col3.metric("Status", "Ready", border=True)

    st.subheader("Normal vs. your medical data")

    normal_values = [1, 100, 70, 20, 80, 22, 0.5, 30]

    features = [
        "Pregnancies", "Glucose", "Blood Pressure",
        "Skin Thickness", "Insulin", "BMI",
        "Diabetes Pedigree Function", "Age"
    ]

    if st.session_state.last_input is not None:

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=features,
            y=normal_values,
            name="Normal Person"
        ))

        fig.add_trace(go.Bar(
            x=features,
            y=st.session_state.last_input,
            name="Your Input"
        ))

        fig.update_layout(
            barmode='group',
            xaxis_title="Medical Features",
            yaxis_title="Values",
            title="Medical Feature Comparison",
            template="plotly_white",
            height=500
        )

        st.plotly_chart(
            fig,
            alt="Grouped comparison of normal reference values and your entered medical values",
        )

    else:
        st.info("Make a prediction first to see the comparison chart.")

# ---------------- PREDICTION PAGE ---------------- #
elif page == "Predict":

    st.title("Predict diabetes", icon=":material/biotech:")
    st.caption("Enter all eight values, then run the prediction.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
            glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=100.0)
            blood_pressure = st.number_input("Blood pressure", min_value=0.0, max_value=200.0, value=70.0)
            skin_thickness = st.number_input("Skin thickness", min_value=0.0, max_value=150.0, value=20.0)

        with col2:
            insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
            bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=22.0)
            dpf = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=10.0, value=0.5)
            age = st.number_input("Age", min_value=1, max_value=120, value=30)

        submitted = st.form_submit_button(
            "Predict now",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    if submitted:
        with st.spinner("Analyzing medical data"):
            input_data = np.array([[pregnancies, glucose, blood_pressure,
                                    skin_thickness, insulin, bmi, dpf, age]])

            st.session_state.last_input = input_data[0]

            input_frame = pd.DataFrame(input_data, columns=[
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age",
            ])
            input_scaled = scaler.transform(input_frame)

            prediction = model.predict(input_scaled)
            probability = model.predict_proba(input_scaled)[0][1]

        if prediction[0] == 1:
            st.error("Diabetic", icon=":material/warning:")
        else:
            st.success("Not diabetic", icon=":material/check_circle:")

        st.caption(f"Estimated diabetes probability: {probability * 100:.2f}%")

        # 📊 Risk Gauge Meter
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Diabetes Risk %"},
            gauge={
                'axis': {'range': [0, 100]},
                'steps': [
                    {'range': [0, 40], 'color': "green"},
                    {'range': [40, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"},
                ],
            }
        ))

        gauge.update_layout(height=400)
        st.plotly_chart(
            gauge,
            alt=f"Diabetes risk gauge showing {probability * 100:.2f} percent",
        )
        st.toast("Prediction complete", icon=":material/check:")

# ---------------- ABOUT PAGE ---------------- #
else:

    st.title("About this project", icon=":material/info:")

    with st.container(border=True):
        st.write(
            "This app predicts whether a person is likely to have diabetes "
            "using eight medical measurements."
        )
        st.markdown(
            """
- **Model:** XGBoost
- **Dataset:** PIMA Indians Diabetes Dataset
- **Features:** 8 medical measurements
"""
        )

    st.caption(
        "This tool supports educational screening and is not a medical diagnosis."
    )