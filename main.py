import pandas as pd

# Student data file load karna
data = pd.read_csv("student_data.csv")

# Students ka data show karna
print(data)

# Dataset ki information show karna
print("\nDataset Information:")
print(data.info())
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Input features
X = data[
    [
        "attendance_pct",
        "previous_gpa",
        "assignment_avg",
        "midterm_score",
        "financial_stress"
    ]
]

# Academic Risk Model
y_academic = data["academic_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_academic, test_size=0.25, random_state=42
)

academic_model = RandomForestClassifier(random_state=42)
academic_model.fit(X_train, y_train)

print("\nAcademic Risk Model Accuracy:")
print(accuracy_score(y_test, academic_model.predict(X_test)))

# Dropout Risk Model
y_dropout = data["dropout_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_dropout, test_size=0.25, random_state=42
)

dropout_model = RandomForestClassifier(random_state=42)
dropout_model.fit(X_train, y_train)

print("\nDropout Risk Model Accuracy:")
print(accuracy_score(y_test, dropout_model.predict(X_test)))

import joblib

joblib.dump(academic_model, "academic_model.pkl")
joblib.dump(dropout_model, "dropout_model.pkl")

print("Both Machine Learning Models Saved Successfully!")
