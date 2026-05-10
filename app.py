# app.py — FINAL CLEAN WHITE UI (Readable Version)

import streamlit as st
import pandas as pd
import random
import os
from predict import run_all_predictions
from food_data import load_food_db, get_meals_for_goal

st.set_page_config(page_title="GymAI Diet Planner", page_icon="🏋️", layout="wide")

# ---------------- SESSION ----------------
if "page" not in st.session_state:
    st.session_state.page = "form"

if "user_data" not in st.session_state:
    st.session_state.user_data = {}

# ---------------- CSS (WHITE CLEAN UI) ----------------
st.markdown("""
<style>

/* White background */
.stApp {
    background-color: #ffffff;
    font-family: 'Segoe UI', sans-serif;
}

/* Container */
.main-box {
    max-width: 900px;
    margin: auto;
}

/* Card */
.card {
    background: #ffffff;
    padding: 30px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
    margin-bottom: 20px;
}

/* Title */
h1 {
    color: #111827 !important;
    font-weight: 800;
    font-size: 36px;
}

/* Section headings */
h3 {
    font-size: 22px;
    font-weight: 700;
    color: #111827;
}

/* Labels */
label {
    font-size: 16px !important;
    font-weight: 600 !important;
    color: #111827 !important;
}

/* Inputs */
input, select {
    font-size: 16px !important;
}

/* Button */
.stButton > button {
    width: 100%;
    background: #2563eb;
    color: white;
    padding: 14px;
    font-size: 16px;
    font-weight: 700;
    border-radius: 10px;
    border: none;
}

.stButton > button:hover {
    background: #1d4ed8;
}

/* Meal cards */
.meal {
    background: #f9fafb;
    padding: 16px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    margin-bottom: 12px;
}

/* Text sizes */
.meal-title {
    font-size: 15px;
    font-weight: 700;
    color: #6b7280;
}

.food-name {
    font-size: 20px;
    font-weight: 800;
    color: #111827;
}

.nutrients {
    font-size: 16px;
    font-weight: 600;
    color: #374151;
}

/* BMI category */
.bmi-cat {
    font-size: 18px;
    font-weight: 700;
    color: #16a34a;
}

/* Goal box */
.goal-box {
    background: #f1f5f9;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    font-size: 16px;
    font-weight: 700;
    color: #111827;
}

/* Metrics */
[data-testid="stMetric"] {
    font-size: 18px;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD ----------------
@st.cache_data
def get_data():
    return load_food_db("nutrients.csv")

df_food = get_data()

if df_food is None or df_food.empty:
    st.error("❌ nutrients.csv missing")
    st.stop()

if not os.path.exists("models/neural_network.pkl"):
    st.error("Run model training first")
    st.stop()

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center;'>🏋️ GymAI Diet Planner</h1>", unsafe_allow_html=True)

# ---------------- PAGE 1 ----------------
if st.session_state.page == "form":

    st.markdown("<div class='main-box'>", unsafe_allow_html=True)
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.markdown("### Enter Your Details")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Name")
        age = st.number_input("Age", 10, 80, 21)
        weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0)

    with col2:
        height = st.number_input("Height (cm)", 100.0, 220.0, 175.0)
        gender = st.selectbox("Gender", ["Male", "Female"])
        activity = st.selectbox("Activity Level", ["Sedentary", "Light", "Moderate", "Active"])

    if st.button("Generate Plan"):
        st.session_state.user_data = {
            "name": name,
            "age": age,
            "weight": weight,
            "height": height,
            "gender": gender,
            "activity": activity
        }
        st.session_state.page = "result"
        st.rerun()

    st.markdown("</div></div>", unsafe_allow_html=True)

# ---------------- PAGE 2 ----------------
elif st.session_state.page == "result":

    data = st.session_state.user_data

    act_map = {
        "Sedentary": "sedentary",
        "Light": "light",
        "Moderate": "moderate",
        "Active": "active"
    }

    result, error = run_all_predictions(
        data["age"], data["weight"], data["height"],
        data["gender"], act_map[data["activity"]]
    )

    if error:
        st.error(error)
        st.stop()

    st.markdown("<div class='main-box'>", unsafe_allow_html=True)

    # -------- Analysis --------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown(f"### Hi {data['name'] or 'User'}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("BMI", result["bmi"])
        st.markdown(f"<div class='bmi-cat'>{result['bmi_cat']}</div>", unsafe_allow_html=True)

    with col2:
        st.metric("Daily Calories", result["tdee"])

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- Goal --------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Recommended Goal")

    c1, c2 = st.columns(2)
    c1.markdown(f"<div class='goal-box'>{result['knn_goal']}</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='goal-box'>{result['nn_goal']}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- Macros --------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Daily Macros")

    m = result["macros"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calories", f"{m['cal']} kcal")
    c2.metric("Protein", f"{m['protein']} g")
    c3.metric("Carbs", f"{m['carbs']} g")
    c4.metric("Fat", f"{m['fat']} g")

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- Meal Plan --------
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### Meal Plan")

    db = get_meals_for_goal(result["goal_key"], df_food)

    for meal in ["breakfast", "lunch", "dinner", "snack"]:
        f = random.choice(db[meal])

        st.markdown(f"""
<div class='meal'>
<div class='meal-title'>{meal.upper()}</div>
<div class='food-name'>{f['name']}</div>
<div class='nutrients'>
Calories: {f['cal']} kcal | Protein: {f['protein']} g | Carbs: {f['carbs']} g | Fat: {f['fat']} g
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # -------- Back --------
    if st.button("Back"):
        st.session_state.page = "form"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)