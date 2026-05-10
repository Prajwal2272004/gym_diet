# predict.py — Load models and run predictions

import numpy as np
import pickle

def load_models():
    try:
        with open("models/random_forest.pkl",    "rb") as f: rf     = pickle.load(f)
        with open("models/linear_regression.pkl","rb") as f: lr     = pickle.load(f)
        with open("models/knn.pkl",              "rb") as f: knn    = pickle.load(f)
        with open("models/neural_network.pkl",   "rb") as f: nn     = pickle.load(f)
        with open("models/scaler.pkl",           "rb") as f: scaler = pickle.load(f)
        return {"rf": rf, "lr": lr, "knn": knn, "nn": nn, "scaler": scaler}, True
    except FileNotFoundError:
        return {}, False

def run_all_predictions(age, weight, height, gender_str, activity_str):
    models, ok = load_models()
    if not ok:
        return None, "Models not found. Run: python train_model.py"

    gender_num   = 1 if gender_str.lower() == "male" else 0
    activity_num = {"sedentary": 0, "light": 1, "moderate": 2, "active": 3}.get(activity_str, 2)
    bmi          = weight / ((height / 100) ** 2)
    X            = np.array([[age, weight, height, gender_num, activity_num, bmi]])
    X_sc         = models["scaler"].transform(X)

    # Random Forest — BMI category
    rf_pred  = models["rf"].predict(X_sc)[0]
    rf_proba = models["rf"].predict_proba(X_sc)[0]
    bmi_labels = {0:"Underweight", 1:"Normal Weight", 2:"Overweight", 3:"Obese"}
    bmi_colors = {0:"#60a5fa", 1:"#34d399", 2:"#fbbf24", 3:"#f87171"}

    # Linear Regression — TDEE
    tdee = max(1200, round(models["lr"].predict(X_sc)[0]))

    # KNN — goal
    knn_pred  = models["knn"].predict(X_sc)[0]
    knn_proba = models["knn"].predict_proba(X_sc)[0]
    goal_map  = {0:"fatLoss", 1:"maintain", 2:"muscleGain"}
    goal_labels = {0:"Fat Loss", 1:"Maintain Weight", 2:"Muscle Gain"}

    # Neural Network — goal
    nn_pred  = models["nn"].predict(X_sc)[0]
    nn_proba = models["nn"].predict_proba(X_sc)[0]

    # Macros
    goal = goal_map[nn_pred]
    if goal == "muscleGain":
        cal = tdee + 300
        protein = round((cal*0.30)/4); carbs = round((cal*0.45)/4); fat = round((cal*0.25)/9)
    elif goal == "fatLoss":
        cal = max(1200, tdee - 400)
        protein = round((cal*0.35)/4); carbs = round((cal*0.35)/4); fat = round((cal*0.30)/9)
    else:
        cal = tdee
        protein = round((cal*0.25)/4); carbs = round((cal*0.50)/4); fat = round((cal*0.25)/9)

    return {
        "bmi":      round(bmi, 1),
        "bmi_cat":  bmi_labels[rf_pred],
        "bmi_color":bmi_colors[rf_pred],
        "bmi_conf": round(max(rf_proba)*100, 1),
        "tdee":     tdee,
        "knn_goal": goal_labels[knn_pred],
        "knn_conf": round(max(knn_proba)*100, 1),
        "nn_goal":  goal_labels[nn_pred],
        "nn_conf":  round(max(nn_proba)*100, 1),
        "goal_key": goal,
        "macros":   {"cal": cal, "protein": protein, "carbs": carbs, "fat": fat}
    }, None
