import streamlit as st
import pickle
import sqlite3
import numpy as np
import pandas as pd
import plotly 
import plotly.express as px
import plotly.graph_objects as go
import bcrypt
from pathlib import Path

# Set the page options before loading model assets or showing app content.
st.set_page_config(
    page_title="Diabetes dashboard",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

# Create the database tables automatically beside this app file.
project_dir = Path(__file__).resolve().parent
database_path = project_dir / "app_data.db"

database_connection = sqlite3.connect(str(database_path))
database_connection.execute(
    """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE NOT NULL,
        password_hash BLOB NOT NULL
    )
    """
)
database_connection.execute(
    """
    CREATE TABLE IF NOT EXISTS assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        date_time TEXT NOT NULL,
        pregnancies INTEGER NOT NULL,
        glucose REAL NOT NULL,
        blood_pressure REAL NOT NULL,
        skin_thickness REAL NOT NULL,
        insulin REAL NOT NULL,
        bmi REAL NOT NULL,
        dpf REAL NOT NULL,
        age INTEGER NOT NULL,
        probability REAL NOT NULL,
        risk_level TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (id)
    )
    """
)
database_connection.commit()
database_connection.close()

# Initialize the account and existing dashboard state once per browser session.
if "logged_in_user_id" not in st.session_state:
    st.session_state.logged_in_user_id = None
if "logged_in_email" not in st.session_state:
    st.session_state.logged_in_email = None
if "last_input" not in st.session_state:
    st.session_state.last_input = None

# Show account screens and stop the app when no user is logged in.
if st.session_state.logged_in_user_id is None:
    st.title("Diabetes ML app", icon=":material/monitor_heart:")
    st.caption("Sign in to use the app and save your health history.")

    login_tab, signup_tab = st.tabs(["Login", "Sign up"])

    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button(
                "Login",
                icon=":material/login:",
                type="primary",
                width="stretch",
            )

        if login_submitted:
            login_email = login_email.strip().lower()
            if login_email == "" or login_password == "":
                st.error("Please enter both email and password.")
            else:
                database_connection = sqlite3.connect(str(database_path))
                user_row = database_connection.execute(
                    "SELECT id, email, password_hash FROM users WHERE email = ?",
                    (login_email,),
                ).fetchone()
                database_connection.close()

                if user_row is None:
                    st.error("Email or password is incorrect.")
                else:
                    password_matches = bcrypt.checkpw(
                        login_password.encode("utf-8"),
                        user_row[2],
                    )
                    if password_matches:
                        st.session_state.logged_in_user_id = user_row[0]
                        st.session_state.logged_in_email = user_row[1]
                        st.rerun()
                    else:
                        st.error("Email or password is incorrect.")

    with signup_tab:
        with st.form("signup_form"):
            signup_email = st.text_input("Email")
            signup_password = st.text_input("Password", type="password")
            signup_submitted = st.form_submit_button(
                "Sign up",
                icon=":material/person_add:",
                type="primary",
                width="stretch",
            )

        if signup_submitted:
            signup_email = signup_email.strip().lower()
            if signup_email == "" or signup_password == "":
                st.error("Please enter both email and password.")
            else:
                database_connection = sqlite3.connect(str(database_path))
                existing_user = database_connection.execute(
                    "SELECT id FROM users WHERE email = ?",
                    (signup_email,),
                ).fetchone()

                if existing_user is not None:
                    database_connection.close()
                    st.error("That email is already registered.")
                else:
                    password_hash = bcrypt.hashpw(
                        signup_password.encode("utf-8"),
                        bcrypt.gensalt(),
                    )
                    database_connection.execute(
                        "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                        (signup_email, password_hash),
                    )
                    database_connection.commit()
                    database_connection.close()
                    st.success("Account created. Please log in.")

    st.stop()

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

# Return simple health suggestions without AI or external services.
def get_health_suggestions(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age, risk_level):
    suggestions = []

    if risk_level == "High" or glucose >= 200:
        suggestions.append("Please consult a doctor.")

    if bmi >= 25:
        suggestions.append(
            "Gradual weight loss and about 150 minutes per week of moderate exercise, "
            "such as brisk walking, may help."
        )

    if glucose >= 140:
        suggestions.append(
            "Cut sugary drinks and refined carbs, and choose high-fibre foods."
        )

    if blood_pressure >= 90:
        suggestions.append(
            "Reduce salt and check your blood pressure regularly."
        )

    if age >= 45:
        suggestions.append("Consider regular diabetes screening.")

    if (
        risk_level != "High"
        and glucose < 200
        and bmi < 25
        and glucose < 140
        and blood_pressure < 90
        and age < 45
    ):
        suggestions.append(
            "Keep healthy habits, including regular activity, balanced meals, "
            "and routine health checks."
        )

    return suggestions

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("Diabetes ML app", icon=":material/monitor_heart:")
st.sidebar.caption("XGBoost-based diabetes prediction")
st.sidebar.caption(f"Signed in: {st.session_state.logged_in_email}")

# Log out and clear the account from this browser session.
if st.sidebar.button("Logout", icon=":material/logout:"):
    st.session_state.logged_in_user_id = None
    st.session_state.logged_in_email = None
    st.rerun()

page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Predict", "My Health History", "About"],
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

        # Display the existing risk gauge with its existing colours.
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

        # Set the saved risk category from the requested probability ranges.
        if probability * 100 < 30:
            risk_level = "Low"
        elif probability * 100 < 70:
            risk_level = "Moderate"
        else:
            risk_level = "High"

        # Save this assessment only for the currently logged-in user.
        database_connection = sqlite3.connect(str(database_path))
        database_connection.execute(
            """
            INSERT INTO assessments (
                user_id,
                date_time,
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                dpf,
                age,
                probability,
                risk_level
            )
            VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                st.session_state.logged_in_user_id,
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                dpf,
                age,
                float(probability),
                risk_level,
            ),
        )
        database_connection.commit()
        database_connection.close()

        # Show the simple health suggestions after the prediction and gauge.
        suggestions = get_health_suggestions(
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            dpf,
            age,
            risk_level,
        )
        st.subheader("Health suggestions")
        for suggestion in suggestions:
            st.write("- " + suggestion)

        st.caption(
            "This is a screening tool for education, not a medical diagnosis. "
            "Please consult a doctor."
        )
        st.toast("Prediction complete", icon=":material/check:")

# ---------------- HEALTH HISTORY PAGE ---------------- #
elif page == "My Health History":
    st.title("My Health History", icon=":material/history:")

    # Read only assessments that belong to the logged-in user.
    database_connection = sqlite3.connect(str(database_path))
    history_rows = database_connection.execute(
        """
        SELECT id, date_time, pregnancies, glucose, blood_pressure,
               skin_thickness, insulin, bmi, dpf, age, probability, risk_level
        FROM assessments
        WHERE user_id = ?
        ORDER BY id DESC
        """,
        (st.session_state.logged_in_user_id,),
    ).fetchall()
    database_connection.close()

    if len(history_rows) == 0:
        st.info("No assessments saved yet.")
    else:
        history_frame = pd.DataFrame(
            history_rows,
            columns=[
                "id",
                "date_time",
                "pregnancies",
                "glucose",
                "blood_pressure",
                "skin_thickness",
                "insulin",
                "bmi",
                "dpf",
                "age",
                "probability",
                "risk_level",
            ],
        )

        # Create a readable table while keeping the newest assessment first.
        display_frame = history_frame.drop(columns=["id"]).copy()
        display_frame["Probability (%)"] = display_frame["probability"] * 100
        display_frame = display_frame.drop(columns=["probability"])
        display_frame = display_frame[
            [
                "date_time",
                "risk_level",
                "Probability (%)",
                "pregnancies",
                "glucose",
                "blood_pressure",
                "skin_thickness",
                "insulin",
                "bmi",
                "dpf",
                "age",
            ]
        ]

        st.dataframe(
            display_frame,
            hide_index=True,
            alt="Your past diabetes assessments, newest first",
        )

        # Sort oldest to newest before drawing each health trend.
        chart_frame = history_frame.sort_values("id", ascending=True).copy()
        chart_frame["Probability (%)"] = chart_frame["probability"] * 100

        st.subheader("Probability over time")
        st.line_chart(
            chart_frame,
            x="date_time",
            y="Probability (%)",
            alt="Your diabetes probability trend over time",
        )

        st.subheader("Glucose over time")
        st.line_chart(
            chart_frame,
            x="date_time",
            y="glucose",
            alt="Your glucose trend over time",
        )

        st.subheader("BMI over time")
        st.line_chart(
            chart_frame,
            x="date_time",
            y="bmi",
            alt="Your BMI trend over time",
        )

        # Compare only the latest two assessments for a plain-text summary.
        if len(history_frame) == 1:
            st.write("There is nothing to compare yet.")
        else:
            latest_probability = history_frame.iloc[0]["probability"] * 100
            previous_probability = history_frame.iloc[1]["probability"] * 100
            difference = latest_probability - previous_probability

            if difference > 0:
                st.write(
                    "Your risk went up by "
                    + f"{difference:.2f}"
                    + " percentage points since your last check."
                )
            elif difference < 0:
                st.write(
                    "Your risk went down by "
                    + f"{abs(difference):.2f}"
                    + " percentage points since your last check."
                )
            else:
                st.write(
                    "Your risk stayed the same as your last check."
                )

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
