
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Student Risk Management System",
    page_icon="🎓",
    layout="wide"
)

# Load Trained Machine Learning Models
academic_model = joblib.load("academic_model.pkl")
dropout_model = joblib.load("dropout_model.pkl")


# Professional Blue Theme
st.markdown("""
<style>

.stApp {
    background-color: #F0F5FC;
}

h1 {
    color: #17365D;
    font-size: 30px !important;
    font-weight: 700;
}

h2 {
    color: #245A91;
    font-size: 24px !important;
}

h3 {
    color: #245A91;
    font-size: 20px !important;
}

p {
    color: #34495E;
    font-size: 16px !important;
}

[data-testid="stSidebar"] {
    background-color: #17365D;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.stButton button {
    background-color: #245A91;
    color: white;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🎓 Student Risk Management")
st.sidebar.write("AI-Based Student Monitoring System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Academic Risk Prediction",
        "Dropout Risk Prediction",
        "Add New Student",
        "Student Records",
        "Risk Analytics",
        "About Project"
    ]
)


# Home Page
if page == "Home":

    st.title("Welcome to Student Risk Management System")

    st.subheader(
        "AI-Based Student Academic Risk Management System"
    )

    st.write("""
    An intelligent platform designed to identify students who may
    face academic difficulties or dropout risks.

    Using Machine Learning techniques, this system analyzes student
    performance and provides early risk predictions to support
    educational institutions.
    """)

    st.divider()

    st.header("About Our System")

    st.write("""
    Our system helps educational institutions monitor student progress,
    identify potential risks, and take timely supportive actions.

    It provides insights into academic performance and dropout
    possibilities through data-driven predictions.
    """)

    st.header("Our Main Objectives")

    col1, col2 = st.columns(2)

    with col1:
        st.info("📚 Academic Risk Prediction")
        st.write("Identifies students who may face academic difficulties.")

        st.info("📊 Risk Analysis")
        st.write("Provides an overview of student risk levels.")

    with col2:
        st.warning("🎓 Dropout Risk Prediction")
        st.write("Identifies students who may be at risk of dropping out.")

        st.success("👥 Student Monitoring")
        st.write("Helps institutions monitor student progress.")

    st.divider()

    st.caption(
        "This system provides decision-support predictions, not final judgments."
    )


# Other Pages


elif page == "Academic Risk Prediction":

    st.title("Academic Risk Prediction")

    st.write("Enter student information to predict academic risk.")

    attendance = st.slider(
        "Attendance Percentage", 0, 100, 75
    )

    gpa = st.number_input(
        "Previous GPA",
        min_value=0.0,
        max_value=4.0,
        value=2.5
    )

    assignment = st.slider(
        "Assignment Average", 0, 100, 60
    )

    midterm = st.slider(
        "Midterm Score", 0, 100, 60
    )

    financial = st.selectbox(
        "Financial Stress",
        ["No", "Yes"]
    )

    if st.button("Predict Academic Risk"):

        student = pd.DataFrame([{
            "attendance_pct": attendance,
            "previous_gpa": gpa,
            "assignment_avg": assignment,
            "midterm_score": midterm,
            "financial_stress": 1 if financial == "Yes" else 0
        }])

        prediction = academic_model.predict(student)[0]

        probability = academic_model.predict_proba(student)[0][1]

        if probability < 0.35:
            st.success("Academic Risk: Low")

        elif probability < 0.65:
            st.warning("Academic Risk: Medium")

        else:
            st.error("Academic Risk: High")

        st.write(
            "Model Risk Probability:",
            round(probability * 100, 2),
            "%"
        )


elif page == "Dropout Risk Prediction":

    st.title("Dropout Risk Prediction")

    st.write("Enter student information to predict dropout risk.")

    attendance = st.slider(
        "Student Attendance", 0, 100, 75,
        key="dropout_attendance"
    )

    gpa = st.number_input(
        "Student GPA",
        min_value=0.0,
        max_value=4.0,
        value=2.5,
        key="dropout_gpa"
    )

    financial = st.selectbox(
        "Financial Stress",
        ["No", "Yes"],
        key="dropout_financial"
    )

    assignment = st.slider(
        "Assignment Performance", 0, 100, 60,
        key="dropout_assignment"
    )

    midterm = st.slider(
        "Midterm Score", 0, 100, 60,
        key="dropout_midterm"
    )

    if st.button("Predict Dropout Risk"):

        student = pd.DataFrame([{
            "attendance_pct": attendance,
            "previous_gpa": gpa,
            "assignment_avg": assignment,
            "midterm_score": midterm,
            "financial_stress": 1 if financial == "Yes" else 0
        }])

        probability = dropout_model.predict_proba(student)[0][1]

        if probability < 0.35:
            st.success("Dropout Risk: Low")

        elif probability < 0.65:
            st.warning("Dropout Risk: Medium")

        else:
            st.error("Dropout Risk: High")

        st.write(
            "Model Risk Probability:",
            round(probability * 100, 2),
                  "%"
        )


elif page == "Add New Student":

    st.title("Add New Student")

    st.write("Enter student details below.")

    student_name = st.text_input("Student Name")

    student_id = st.number_input(
        "Student ID", min_value=1, step=1
    )

    attendance = st.number_input(
        "Attendance Percentage", min_value=0, max_value=100
    )

    gpa = st.number_input(
        "Previous GPA", min_value=0.0, max_value=4.0
    )

    assignment = st.number_input(
        "Assignment Average", min_value=0, max_value=100
    )

    midterm = st.number_input(
        "Midterm Marks", min_value=0, max_value=100
    )

    financial = st.selectbox(
        "Financial Stress", ["No", "Yes"]
    )

    if st.button("Save Student"):

        df = pd.read_csv("student_data.csv")

        if student_name.strip() == "":
            st.error("Please enter student name.")

        elif student_id in df["student_id"].values:
            st.error("This Student ID already exists.")

        else:
            student_features = pd.DataFrame([{
                "attendance_pct": attendance,
                "previous_gpa": gpa,
                "assignment_avg": assignment,
                "midterm_score": midterm,
                "financial_stress": 1 if financial == "Yes" else 0
            }])

            # Academic Risk Prediction
            academic_prediction = int(
                academic_model.predict(student_features)[0]
            )

            academic_probability = float(
                academic_model.predict_proba(student_features)[0][1]
            )

            # Dropout Risk Prediction
            dropout_prediction = int(
                dropout_model.predict(student_features)[0]
            )

            dropout_probability = float(
                dropout_model.predict_proba(student_features)[0][1]
            )

            # Risk Levels
            def get_risk_level(probability):
                if probability < 0.35:
                    return "Low"
                elif probability < 0.65:
                    return "Medium"
                else:
                    return "High"

            academic_level = get_risk_level(academic_probability)
            dropout_level = get_risk_level(dropout_probability)

            # Save Student and Predictions
            new_student = pd.DataFrame([{
                "student_id": int(student_id),
                "student_name": student_name,
                "attendance_pct": attendance,
                "previous_gpa": gpa,
                "assignment_avg": assignment,
                "midterm_score": midterm,
                "financial_stress": 1 if financial == "Yes" else 0,
                "academic_risk": academic_prediction,
                "dropout_risk": dropout_prediction,
                "academic_probability": round(academic_probability * 100, 2),
                "dropout_probability": round(dropout_probability * 100, 2),
                "academic_level": academic_level,
                "dropout_level": dropout_level
            }])

            df = pd.concat([df, new_student], ignore_index=True)

            df.to_csv("student_data.csv", index=False)

            st.success("Student data and risk predictions saved successfully!")

            st.subheader("Student Risk Results")

            st.write("Academic Risk:", academic_level)
            st.write("Academic Risk Probability:",
                     round(academic_probability * 100, 2), "%")

            st.write("Dropout Risk:", dropout_level)
            st.write("Dropout Risk Probability:",
                     round(dropout_probability * 100, 2), "%")
            
elif page == "Add New Student":

    st.title("Add New Student")
    st.write("Enter the student's information below.")

    student_id = st.number_input("Student ID", min_value=1, step=1)
    student_name = st.text_input("Student Name")
    attendance = st.slider("Attendance Percentage", 0, 100, 75)
    gpa = st.number_input("Previous GPA", min_value=0.0, max_value=4.0, value=2.5)
    assignment = st.slider("Assignment Average", 0, 100, 60)
    midterm = st.slider("Midterm Score", 0, 100, 60)
    financial = st.selectbox("Financial Stress", ["No", "Yes"])

    if st.button("Add Student"):

        if student_name.strip() == "":
            st.error("Please enter Student Name.")

        else:
            df = pd.read_csv("student_data.csv")

            if student_id in df["student_id"].values:
                st.error("This Student ID already exists.")

            else:
                student_features = pd.DataFrame([{
                    "attendance_pct": attendance,
                    "previous_gpa": gpa,
                    "assignment_avg": assignment,
                    "midterm_score": midterm,
                    "financial_stress": 1 if financial == "Yes" else 0
                }])

                academic_probability = academic_model.predict_proba(student_features)[0][1]
                dropout_probability = dropout_model.predict_proba(student_features)[0][1]

                academic_prediction = int(academic_model.predict(student_features)[0])
                dropout_prediction = int(dropout_model.predict(student_features)[0])

                new_student = {
                    "student_id": student_id,
                    "student_name": student_name,
                    "attendance_pct": attendance,
                    "previous_gpa": gpa,
                    "assignment_avg": assignment,
                    "midterm_score": midterm,
                    "financial_stress": 1 if financial == "Yes" else 0,
                    "academic_risk": academic_prediction,
                    "dropout_risk": dropout_prediction,
                    "academic_probability": academic_probability,
                    "dropout_probability": dropout_probability
                }

                new_record = pd.DataFrame([new_student])
                df = pd.concat([df, new_record], ignore_index=True)
                df.to_csv("student_data.csv", index=False)

                st.success("Student Record Added Successfully!")
                st.write("Academic Risk Probability:", round(academic_probability * 100, 2), "%")
                st.write("Dropout Risk Probability:", round(dropout_probability * 100, 2), "%")

elif page == "Student Records":





    st.title("Student Records")

    st.write("View and search student information.")

    df = pd.read_csv("student_data.csv")

    search_id = st.number_input(
        "Search Student by ID",
        min_value=1,
        step=1
    )

    if st.button("Search Student"):
        result = df[df["student_id"] == search_id]

        if not result.empty:
            st.success("Student Record Found!")
            st.dataframe(result, use_container_width=True)
        else:
            st.error("Student ID not found.")

    st.divider()

    st.subheader("All Student Records")

    st.dataframe(df, use_container_width=True)


elif page == "Risk Analytics":

    st.title("Student Risk Analytics")

    st.write("Overview of student academic and dropout risks.")

    df = pd.read_csv("student_data.csv")

    academic_count = df["academic_risk"].sum()
    dropout_count = df["dropout_risk"].sum()
    total = len(df)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", total)
    col2.metric("Academic High Risk", int(academic_count))
    col3.metric("Dropout High Risk", int(dropout_count))

    st.divider()

    st.subheader("Academic Risk Distribution")

    academic_chart = df["academic_risk"].value_counts().sort_index()
    st.bar_chart(academic_chart)

    st.subheader("Dropout Risk Distribution")

    dropout_chart = df["dropout_risk"].value_counts().sort_index()
    st.bar_chart(dropout_chart)



elif page == "About Project":

    st.title("About Our Project")

    st.subheader("AI-Based Student Academic Risk Management System")

    st.write("""
    This project is designed to help educational institutions
    identify students who may face academic difficulties or
    have a possibility of dropping out.
    """)

    st.divider()

    st.header("Machine Learning Models")

    st.write("""
    Machine Learning techniques can analyze student information
    and identify patterns related to academic performance
    and dropout risk.
    """)

    st.info("Academic Risk Model: Identifies possible academic difficulties.")

    st.info("Dropout Risk Model: Estimates the possibility of student dropout.")

    st.divider()

    st.header("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    """)

    st.header("Project Objectives")

    st.write("""
    1. Identify students who may need academic support.
    2. Estimate student dropout risk.
    3. Present student information through analytics.
    4. Support educational institutions in early intervention.
    """)

    st.divider()

    st.caption(
        "This project is an educational decision-support system. "
        "Predictions should not be treated as final judgments."
    )
 

