import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Student Performance Detection")

st.title("🎓 Student Performance Detection")
st.write("Predict final score and pass/fail using ML")

# Load dataset
data = pd.read_excel("student_performance2.xlsx")

X = data[["studytime", "attendance", "assignment", "CT1", "CT2"]]
y = data["Final"]

# Train model
model = LinearRegression()
model.fit(X, y)

st.subheader("Enter Student Details")

studytime = st.selectbox("Study Time (1–4)", [1, 2, 3, 4])
attendance = st.slider("Attendance (%)", 0, 100, 75)
assignment = st.slider("Assignment (0–10)", 0, 10, 5)
ct1 = st.slider("CT1 (0–40)", 0, 40, 20)
ct2 = st.slider("CT2 (0–40)", 0, 40, 20)

if st.button("Predict"):
    user_data = [[studytime, attendance, assignment, ct1, ct2]]
    score = round(model.predict(user_data)[0])
    result = "PASS ✅" if score > 40 else "FAIL ❌"

    st.success(f"Final Score: {score}")
    st.write(f"Result: {result}")
