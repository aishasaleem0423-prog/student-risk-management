
import streamlit as st

st.set_page_config(
    page_title="Student Risk Management",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS for professional design
st.markdown("""
<style>
.stApp {
    background-color: #F2F6FC;
}

h1 {
    color: #17365D;
}

h2, h3 {
    color: #24527A;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE6F1;
}

.stButton button {
    background-color: #245A9C;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# Dashboard heading
st.title("🎓 Student Risk Management System")

st.write(
    "AI-Based Academic Performance and Dropout Risk Monitoring"
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")
st.sidebar.write("Student Risk Management")
st.sidebar.info("Academic & Dropout Risk Analysis")

# Dashboard metrics
st.subheader("Dashboard Overview")

import pandas as pd

data = pd.read_csv("student_data.csv")

total_students = len(data)

academic_risk_count = data["academic_risk"].sum()

dropout_risk_count = data["dropout_risk"].sum()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Students", total_students)

with col2:
    st.metric("Academic Risk", academic_risk_count)

with col3:
    st.metric("Dropout Risk", dropout_risk_count)

st.divider()

st.subheader("Welcome to Student Risk Dashboard")

st.write(
    "This system helps identify students who may need "
    "academic support or additional assistance."
)
import matplotlib.pyplot as plt

st.divider()

st.subheader("📊 Academic Risk Analysis")

risk_count = data["academic_risk"].value_counts()

fig, ax = plt.subplots()

ax.pie(
    [
        risk_count.get(0, 0),
        risk_count.get(1, 0)
    ],
    labels=["Low Risk", "High Risk"],
    autopct="%1.1f%%",
    startangle=90
)

ax.set_title("Academic Risk Distribution")

st.pyplot(fig)

st.divider()

st.subheader("📊 Dropout Risk Analysis")

dropout_count = data["dropout_risk"].value_counts()

fig2, ax2 = plt.subplots()

ax2.pie(
    [
        dropout_count.get(0, 0),
        dropout_count.get(1, 0)
    ],
    labels=["Low Risk", "High Risk"],
    autopct="%1.1f%%",
    startangle=90
)

ax2.set_title("Dropout Risk Distribution")

st.pyplot(fig2)

from sklearn.ensemble import RandomForestClassifier

st.divider()

st.header("🎯 Student Risk Prediction")

features = [
    "attendance_pct",
    "previous_gpa",
    "assignment_avg",
    "midterm_score",
    "financial_stress"
]

X = data[features]

academic_model = RandomForestClassifier(random_state=42)
academic_model.fit(X, data["academic_risk"])

dropout_model = RandomForestClassifier(random_state=42)
dropout_model.fit(X, data["dropout_risk"])

st.subheader("Enter Student Details")

attendance = st.number_input("Attendance (%)", 0, 100, 70)
gpa = st.number_input("Previous GPA", 0.0, 4.0, 2.5)
assignment = st.number_input("Assignment Average", 0, 100, 60)
midterm = st.number_input("Midterm Score", 0, 100, 60)

financial = st.selectbox("Financial Stress", ["No", "Yes"])

if st.button("Predict Student Risk"):

    student = pd.DataFrame([[
        attendance,
        gpa,
        assignment,
        midterm,
        1 if financial == "Yes" else 0
    ]], columns=features)

    academic_result = academic_model.predict(student)[0]
    dropout_result = dropout_model.predict(student)[0]

    st.subheader("Prediction Results")

    if academic_result == 1:
        st.error("Academic Risk: High")
    else:
        st.success("Academic Risk: Low")

    if dropout_result == 1:
        st.error("Dropout Risk: High")
    else:
        st.success("Dropout Risk: Low")
st.divider()

st.header("📋 Student Records")

records = data.copy()

records["Academic Status"] = records["academic_risk"].map({
    0: "Low Risk",
    1: "High Risk"
})

records["Dropout Status"] = records["dropout_risk"].map({
    0: "Low Risk",
    1: "High Risk"
})

st.dataframe(
    records[
        [
            "student_id",
            "attendance_pct",
            "previous_gpa",
            "Academic Status",
            "Dropout Status"
        ]
    ],
    use_container_width=True
)

st.divider()

st.header("🔍 Search Student")

student_id = st.number_input(
    "Enter Student ID",
    min_value=1,
    step=1
)

if st.button("Search Student"):

    result = records[records["student_id"] == student_id]

    if not result.empty:
        st.success("Student Record Found!")
        st.dataframe(result, use_container_width=True)
    else:
        st.warning("Student Not Found!")
