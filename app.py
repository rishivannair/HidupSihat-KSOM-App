
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="HidupSihat Malaysia",
    page_icon="💪",
    layout="centered"
)

# Load trained KSOM model
model = joblib.load("ksom_model.pkl")

som = model["som"]
scaler = model["scaler"]
neuron_cluster_labels = model["neuron_cluster_labels"]
feature_names = model["feature_names"]
som_cols = model["som_cols"]

# Cluster names and recommendations
cluster_info = {
    0: {
        "name": "High-Stress, Poor-Diet Lifestyle",
        "programme": "Stress Management and Nutrition Improvement",
        "recommendation": "Join a wellness programme that focuses on stress management, balanced nutrition and maintaining regular physical activity."
    },
    1: {
        "name": "Low-Activity, Low-Stress Lifestyle",
        "programme": "Beginner Fitness and Physical Activity",
        "recommendation": "Start with manageable exercise sessions, gradually increase daily steps and improve dietary habits."
    },
    2: {
        "name": "Active, Higher-BMI Lifestyle",
        "programme": "Active Fitness and Balanced Nutrition",
        "recommendation": "Maintain regular exercise and focus on balanced nutrition, sustainable fitness goals and overall wellbeing."
    },
    3: {
        "name": "Health-Conscious, Higher-Spending Lifestyle",
        "programme": "Premium Fitness and Nutrition Programme",
        "recommendation": "Maintain healthy habits through structured workouts, nutrition guidance and personalised wellness services."
    }
}

# Application title
st.title("💪 HidupSihat Malaysia")
st.subheader("Customer Lifestyle Segmentation System")

st.write(
    "Enter a customer's lifestyle information below. "
    "The trained KSOM model will identify the customer's "
    "lifestyle segment and recommend a suitable programme."
)

st.divider()

# Customer input form
with st.form("customer_form"):

    st.subheader("Customer Lifestyle Information")

    age = st.number_input("Age", min_value=20, max_value=60, value=30)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0, step=0.1)
    workout_freq = st.number_input("Workout Frequency (days per week)", min_value=0, max_value=7, value=3)
    avg_steps = st.number_input("Average Daily Steps", min_value=0, max_value=30000, value=7000)
    monthly_spend = st.number_input("Monthly Spending (RM)", min_value=0.0, max_value=5000.0, value=150.0)
    stress_level = st.slider("Stress Level (1-10)", min_value=1, max_value=10, value=5)
    sleep_hours = st.number_input("Sleep Hours per Night", min_value=0.0, max_value=24.0, value=7.0, step=0.1)
    diet_quality = st.slider("Diet Quality (1-10)", min_value=1, max_value=10, value=5)

    submitted = st.form_submit_button("Predict Customer Group")

# Prediction
if submitted:

    customer_data = pd.DataFrame([[
        age,
        bmi,
        workout_freq,
        avg_steps,
        monthly_spend,
        stress_level,
        sleep_hours,
        diet_quality
    ]], columns=feature_names)

    # Scale input using the original training scaler
    customer_scaled = scaler.transform(customer_data)

    # Find Best Matching Unit
    winner = som.winner(customer_scaled[0])

    # Convert neuron position into a 1D index
    neuron_index = winner[0] * som_cols + winner[1]

    # Predict customer cluster
    predicted_cluster = int(neuron_cluster_labels[neuron_index])

    result = cluster_info[predicted_cluster]

    st.divider()
    st.success("Customer prediction completed!")

    st.subheader("Prediction Result")
    st.metric("Predicted KSOM Cluster", f"Cluster {predicted_cluster}")
    st.write("**Lifestyle Segment:**", result["name"])

    st.subheader("Recommended Programme")
    st.info(result["programme"])

    st.write(result["recommendation"])

    st.caption(
        "This prediction is based on lifestyle patterns in the training dataset. "
        "It is intended to support wellness recommendations, not provide medical advice."
    )
