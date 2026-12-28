import streamlit as st
import pickle
import json
import sqlite3
import numpy as np
import tensorflow  
import pandas as pd
import plotly.graph_objects as go
import bcrypt
from pathlib import Path
from tensorflow.keras.models import load_model
import model_utils  # noqa: F401 - required to unpickle custom estimators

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
    CREATE TABLE IF NOT EXISTS hba1c_assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        date_time TEXT NOT NULL,
        age REAL NOT NULL,
        gender INTEGER NOT NULL,
        bmi REAL NOT NULL,
        blood_pressure_systolic REAL NOT NULL,
        glucose_level REAL NOT NULL,
        hba1c REAL NOT NULL,
        family_history INTEGER NOT NULL,
        hypertension_status INTEGER NOT NULL,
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

# Load the selected model and scaler.
@st.cache_resource
def load_prediction_assets():
    project_dir = Path(__file__).resolve().parent
    with open(project_dir / "best_model.json", encoding="utf-8") as details_file:
        model_details = json.load(details_file)
    name = model_details["name"]
    model_files = {
        "SVM": "svm.pkl",
        "XGBClassifier": "xgb.pkl",
        "SplineLogReg": "spline_lr.pkl",
        "FactorizedBayes": "factorized_bayes.pkl",
        "Ensemble": "ensemble.pkl",
    }
    if name == "MLP":
        model = load_model(project_dir / "mlp.keras")
    elif name == "LSTM":
        model = load_model(project_dir / "lstm.keras")
    elif name in model_files:
        with open(project_dir / model_files[name], "rb") as model_file:
            model = pickle.load(model_file)
    else:
        raise ValueError(f"Unknown model name in best_model.json: {name}")
    with open(project_dir / "scaler.pkl", "rb") as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler, float(model_details["threshold"]), name

model, scaler, threshold, best_model_name = load_prediction_assets()

# Classify the likely diabetes type using the requested screening rules.
def classify_diabetes_type(
    hba1c,
    glucose,
    bmi,
    is_pregnant,
    age_at_diagnosis,
    on_insulin_now,
    insulin_started_within_1yr,
):
    if hba1c < 5.7 and glucose < 140:
        return "No diabetes pattern", "HbA1c and glucose are in the normal range."
    if hba1c < 6.5 and glucose < 200:
        return "Prediabetes range", "HbA1c 5.7-6.4%. Type classification does not apply."
    if is_pregnant:
        return "Possible gestational diabetes", "Needs confirmation by an obstetrician."
    if age_at_diagnosis is None:
        return (
            "Probable Type 2 (default)",
            "Most diabetes cases are Type 2. Type cannot be determined without diagnosis history.",
        )
    if age_at_diagnosis < 30 and on_insulin_now and insulin_started_within_1yr:
        return (
            "Probable Type 1",
            "Diagnosed before 30 and on insulin since early after diagnosis.",
        )
    if age_at_diagnosis < 40 and on_insulin_now and insulin_started_within_1yr:
        return "Possible Type 1", "Needs antibody testing."
    if on_insulin_now and insulin_started_within_1yr and bmi < 25:
        return (
            "Possible adult-onset insulin-dependent diabetes (e.g. LADA)",
            "Needs antibody and C-peptide tests.",
        )
    return "Probable Type 2", "Pattern fits Type 2. Confirm with a clinician."

# Load cleaned dataset values for prediction input limits and chart references.
dataset = pd.read_csv(project_dir / "diabetes_dataset Version 2.csv")
dataset = dataset.drop_duplicates().dropna()

# Return a probability from the selected model using its required input format.
def predict_probability(model, model_name, input_frame, scaler):
    if model_name == "MLP":
        scaled_input = scaler.transform(input_frame)
        return float(model.predict(scaled_input, verbose=0)[0][0])
    if model_name == "LSTM":
        scaled_input = scaler.transform(input_frame)
        lstm_input = scaled_input.reshape(1, scaled_input.shape[1], 1)
        return float(model.predict(lstm_input, verbose=0)[0][0])
    return float(model.predict_proba(input_frame)[0][1])

# Return simple health suggestions without AI or external services.
def get_health_suggestions(glucose, blood_pressure, bmi, age, risk_level):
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

# Show the sidebar and page navigation.
st.sidebar.title("Diabetes ML app", icon=":material/monitor_heart:")
st.sidebar.caption(f"{best_model_name}-based diabetes prediction")
st.sidebar.caption(f"Signed in: {st.session_state.logged_in_email}")

if st.sidebar.button("Logout", icon=":material/logout:"):
    st.session_state.logged_in_user_id = None
    st.session_state.logged_in_email = None
    st.rerun()

page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Predict", "My Health History", "About"],
)

# Show the dashboard.
if page == "Dashboard":

    st.title("Diabetes prediction dashboard", icon=":material/analytics:")

    col1, col2, col3 = st.columns(3)

    col1.metric("Model", best_model_name, border=True)
    col2.metric("Features", str(len(scaler.feature_names_in_)), border=True)
    if st.session_state.last_input is None:
        col3.metric("Status", "Waiting", border=True)
    else:
        col3.metric("Status", "Ready", border=True)

    st.subheader("Normal vs. your medical data")

    features = ["Age", "BMI", "Blood pressure", "Glucose", "HbA1c"]
    normal_values = [
        float(dataset[column].median())
        for column in [
            "Age",
            "BMI",
            "Blood_Pressure_Systolic",
            "Glucose_Level",
            "HbA1c",
        ]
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

# Show prediction inputs and results.
elif page == "Predict":

    st.title("Predict diabetes", icon=":material/biotech:")
    st.caption(
        "Enter all eight values, then run the prediction. Type guidance is rule-based "
        "because the dataset has no diabetes-type labels."
    )

    # Collect optional type-guidance details outside the form for responsive fields.
    is_pregnant = st.checkbox("Pregnant")
    already_diagnosed = st.checkbox("Already diagnosed with diabetes?")
    if already_diagnosed:
        age_at_diagnosis = st.number_input(
            "Age at diagnosis",
            min_value=0,
            max_value=int(dataset["Age"].max()),
            value=min(30, int(dataset["Age"].max())),
        )
        on_insulin_now = st.checkbox("Taking insulin now")
        insulin_started_within_1yr = st.checkbox(
            "Started insulin within 1 year of diagnosis"
        )
    else:
        age_at_diagnosis = None
        on_insulin_now = False
        insulin_started_within_1yr = False

    # Collect the eight model features with ranges and defaults from the CSV.
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=int(dataset["Age"].min()),
                max_value=int(dataset["Age"].max()),
                value=int(dataset["Age"].median()),
            )
            gender_options = sorted(dataset["Gender"].unique().tolist())
            gender = st.selectbox(
                "Gender",
                gender_options,
                index=gender_options.index(dataset["Gender"].mode().iloc[0]),
            )
            bmi = st.number_input(
                "BMI",
                min_value=float(dataset["BMI"].min()),
                max_value=float(dataset["BMI"].max()),
                value=float(dataset["BMI"].median()),
            )
            blood_pressure = st.number_input(
                "Blood pressure (systolic)",
                min_value=float(dataset["Blood_Pressure_Systolic"].min()),
                max_value=float(dataset["Blood_Pressure_Systolic"].max()),
                value=float(dataset["Blood_Pressure_Systolic"].median()),
            )

        with col2:
            glucose = st.number_input(
                "Glucose level",
                min_value=float(dataset["Glucose_Level"].min()),
                max_value=float(dataset["Glucose_Level"].max()),
                value=float(dataset["Glucose_Level"].median()),
            )
            hba1c = st.number_input(
                "HbA1c",
                min_value=float(dataset["HbA1c"].min()),
                max_value=float(dataset["HbA1c"].max()),
                value=float(dataset["HbA1c"].median()),
            )
            family_history_options = sorted(
                dataset["Family_History"].unique().tolist()
            )
            family_history = st.selectbox(
                "Family history",
                family_history_options,
                index=family_history_options.index(
                    dataset["Family_History"].mode().iloc[0]
                ),
            )
            hypertension_options = sorted(
                dataset["Hypertension_Status"].unique().tolist()
            )
            hypertension_status = st.selectbox(
                "Hypertension status",
                hypertension_options,
                index=hypertension_options.index(
                    dataset["Hypertension_Status"].mode().iloc[0]
                ),
            )

        submitted = st.form_submit_button(
            "Predict now",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    if submitted:
        with st.spinner("Analyzing medical data"):
            feature_values = {
                "Age": age,
                "Gender": {"Female": 0, "Male": 1}[gender],
                "BMI": bmi,
                "Blood_Pressure_Systolic": blood_pressure,
                "Glucose_Level": glucose,
                "HbA1c": hba1c,
                "Family_History": {"No": 0, "Yes": 1}[family_history],
                "Hypertension_Status": {"No": 0, "Yes": 1}[hypertension_status],
            }
            input_frame = pd.DataFrame(
                [feature_values],
                columns=scaler.feature_names_in_,
            )
            st.session_state.last_input = np.array(
                [age, bmi, blood_pressure, glucose, hba1c]
            )
            probability = predict_probability(
                model,
                best_model_name,
                input_frame,
                scaler,
            )

        if probability >= threshold:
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

        # Always show the requested rule-based diabetes-type screening result.
        type_label, type_explanation = classify_diabetes_type(
            hba1c,
            glucose,
            bmi,
            is_pregnant,
            age_at_diagnosis,
            on_insulin_now,
            insulin_started_within_1yr,
        )
        st.info(f"**{type_label}**\n\n{type_explanation}")
        st.caption(
            "Type shown is a screening pattern based on published criteria, "
            "not a diagnosis. Confirm with antibody and C-peptide tests."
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
            INSERT INTO hba1c_assessments (
                user_id,
                date_time,
                age,
                gender,
                bmi,
                blood_pressure_systolic,
                glucose_level,
                hba1c,
                family_history,
                hypertension_status,
                probability,
                risk_level
            )
            VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                st.session_state.logged_in_user_id,
                age,
                feature_values["Gender"],
                bmi,
                blood_pressure,
                glucose,
                hba1c,
                feature_values["Family_History"],
                feature_values["Hypertension_Status"],
                float(probability),
                risk_level,
            ),
        )
        database_connection.commit()
        database_connection.close()

        # Show the simple health suggestions after the prediction and gauge.
        suggestions = get_health_suggestions(
            glucose,
            blood_pressure,
            bmi,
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

# Show health history.
elif page == "My Health History":
    st.title("My Health History", icon=":material/history:")

    # Read only assessments that belong to the logged-in user.
    database_connection = sqlite3.connect(str(database_path))
    history_rows = database_connection.execute(
        """
        SELECT id, date_time, age, gender, bmi, blood_pressure_systolic,
               glucose_level, hba1c, family_history, hypertension_status,
               probability, risk_level
        FROM hba1c_assessments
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
                "age",
                "gender",
                "bmi",
                "blood_pressure_systolic",
                "glucose_level",
                "hba1c",
                "family_history",
                "hypertension_status",
                "probability",
                "risk_level",
            ],
        )

        # Create a readable table while keeping the newest assessment first.
        display_frame = history_frame.drop(columns=["id"]).copy()
        display_frame["Probability (%)"] = display_frame["probability"] * 100
        display_frame = display_frame.drop(columns=["probability"])
        display_frame["gender"] = display_frame["gender"].map(
            {0: "Female", 1: "Male"}
        )
        display_frame["family_history"] = display_frame["family_history"].map(
            {0: "No", 1: "Yes"}
        )
        display_frame["hypertension_status"] = display_frame[
            "hypertension_status"
        ].map({0: "No", 1: "Yes"})
        display_frame = display_frame[
            [
                "date_time",
                "risk_level",
                "Probability (%)",
                "age",
                "gender",
                "bmi",
                "blood_pressure_systolic",
                "glucose_level",
                "hba1c",
                "family_history",
                "hypertension_status",
            ]
        ]
        display_frame = display_frame.rename(
            columns={
                "date_time": "Date and time",
                "risk_level": "Risk level",
                "age": "Age",
                "gender": "Gender",
                "bmi": "BMI",
                "blood_pressure_systolic": "Systolic blood pressure",
                "glucose_level": "Glucose",
                "hba1c": "HbA1c",
                "family_history": "Family history",
                "hypertension_status": "Hypertension",
            }
        )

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
            y="glucose_level",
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

# Show project information.
else:

    st.title("About this project", icon=":material/info:")

    with st.container(border=True):
        st.write(
            "This app predicts whether a person is likely to have diabetes "
            "using eight medical measurements."
        )
        st.markdown(
            f"""
- **Model:** {best_model_name}
- **Dataset:** Mendeley Type 2 diabetes dataset (1,500 records, includes HbA1c)
- **Features:** 8 medical measurements
"""
        )

    st.caption(
        "This tool supports educational screening and is not a medical diagnosis."
    )
