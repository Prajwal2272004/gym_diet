# train_model.py — Train all 4 AI/ML models
# RUN THIS ONCE FIRST before app.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import pickle
import os

np.random.seed(42)
N = 2000

ages     = np.random.randint(16, 65, N)
weights  = np.random.uniform(40, 130, N)
heights  = np.random.uniform(150, 200, N)
genders  = np.random.randint(0, 2, N)
activity = np.random.randint(0, 4, N)
bmi      = weights / ((heights / 100) ** 2)

bmi_labels    = np.where(bmi < 18.5, 0, np.where(bmi < 25.0, 1, np.where(bmi < 30.0, 2, 3)))
activity_mult = np.array([1.2, 1.375, 1.55, 1.725])[activity]
bmr           = np.where(genders == 1,
                    10*weights + 6.25*heights - 5*ages + 5,
                    10*weights + 6.25*heights - 5*ages - 161)
tdee          = bmr * activity_mult + np.random.normal(0, 50, N)
goal_labels   = np.where(bmi >= 25, 0, np.where(bmi >= 18.5, 1, 2))

X         = np.column_stack([ages, weights, heights, genders, activity, bmi])
X_train, X_test, yc_train, yc_test = train_test_split(X, bmi_labels,  test_size=0.2, random_state=42)
_,       _,      yt_train, yt_test  = train_test_split(X, tdee,        test_size=0.2, random_state=42)
_,       _,      yg_train, yg_test  = train_test_split(X, goal_labels, test_size=0.2, random_state=42)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\n🌲 Training Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train_sc, yc_train)
print(f"   Accuracy: {accuracy_score(yc_test, rf.predict(X_test_sc))*100:.2f}%")

print("📈 Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train_sc, yt_train)
print(f"   RMSE: {np.sqrt(mean_squared_error(yt_test, lr.predict(X_test_sc))):.2f} kcal")

print("🔍 Training KNN Classifier (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(X_train_sc, yg_train)
print(f"   Accuracy: {accuracy_score(yg_test, knn.predict(X_test_sc))*100:.2f}%")

print("🧠 Training Neural Network (ReLU activation)...")
nn = MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation="relu",
                   solver="adam", max_iter=500, random_state=42,
                   learning_rate_init=0.001, early_stopping=True)
nn.fit(X_train_sc, yg_train)
print(f"   Accuracy: {accuracy_score(yg_test, nn.predict(X_test_sc))*100:.2f}%")

os.makedirs("models", exist_ok=True)
with open("models/random_forest.pkl",    "wb") as f: pickle.dump(rf,     f)
with open("models/linear_regression.pkl","wb") as f: pickle.dump(lr,     f)
with open("models/knn.pkl",              "wb") as f: pickle.dump(knn,    f)
with open("models/neural_network.pkl",   "wb") as f: pickle.dump(nn,     f)
with open("models/scaler.pkl",           "wb") as f: pickle.dump(scaler, f)

print("\n✅ All 4 models saved to /models/ folder!")
