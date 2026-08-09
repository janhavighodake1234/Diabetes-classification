import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Set page configuration
st.set_page_config(
    page_title="Diabetes Prediction App", page_icon="🩺", layout="centered"
)


# Load the trained model pipeline
@st.cache_resource
def load_model():
  with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)
  return model


model = load_model()

# App Header
st.title("🩺 Diabetes Prediction App")
st.markdown(
    "Please enter the patient's clinical details below to predict the risk of"
    " diabetes."
)

st.divider()

# Input Form Layout
with st.form("prediction_form"):
  col1, col2 = st.columns(2)

  with col1:
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=30.0)
    hypertension = st.selectbox(
        "Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    heart_disease = st.selectbox(
        "Heart Disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )

  with col2:
    smoking_history = st.selectbox(
        "Smoking History",
        ["never", "former", "current", "not current", "ever", "No Info"],
    )
    bmi = st.number_input(
        "BMI (Body Mass Index)", min_value=10.0, max_value=100.0, value=25.0
    )
    HbA1c_level = st.number_input(
        "HbA1c Level", min_value=3.0, max_value=15.0, value=5.5
    )
    blood_glucose_level = st.number_input(
        "Blood Glucose Level", min_value=50, max_value=300, value=100
    )

  submit_button = st.form_submit_button(
      label="Predict Diabetes Risk", use_container_width=True
)

# Prediction Logic
if submit_button:
  # Construct input dataframe matching the original training columns
  input_data = pd.DataFrame({
      "gender": [gender],
      "age": [age],
      "hypertension": [hypertension],
      "heart_disease": [heart_disease],
      "smoking_history": [smoking_history],
      "bmi": [bmi],
      "HbA1c_level": [HbA1c_level],
      "blood_glucose_level": [blood_glucose_level],
  })

  try:
    # Make prediction using the loaded pipeline (handles scaling/encoding automatically)
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.subheader("Prediction Results")

    if prediction[0] == 1:
      st.error(
          "⚠️ **The model predicts that the patient is likely to have"
          f" diabetes.** (Confidence:"
          f" {prediction_proba[0][1]*100:.2f}%)"
      )
    else:
      st.success(
          "✅ **The model predicts that the patient is unlikely to have"
          f" diabetes.** (Confidence:"
          f" {prediction_proba[0][0]*100:.2f}%)"
      )

  except Exception as e:
     st.error(f"An error occurred during prediction: {e}")