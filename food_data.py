# food_data.py — Load and filter nutrients.csv by fitness goal

import pandas as pd
import random

def load_food_db(csv_path="nutrients.csv"):
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        return None

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    rename_map = {}
    for col in df.columns:
        if "name"    in col: rename_map[col] = "name"
        if "calorie" in col: rename_map[col] = "cal"
        if "protein" in col: rename_map[col] = "protein"
        if "carb"    in col: rename_map[col] = "carbs"
        if "fat"     in col: rename_map[col] = "fat"
    df = df.rename(columns=rename_map)

    needed = ["name", "cal", "protein", "carbs", "fat"]
    df = df[[c for c in needed if c in df.columns]].dropna()
    for col in ["cal", "protein", "carbs", "fat"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df = df[df["cal"] > 0].reset_index(drop=True)
    return df

def get_meals_for_goal(goal, df):
    if df is None or df.empty:
        return None
    if goal == "muscleGain":
        f = df[(df["cal"] >= 300) & (df["cal"] <= 700) & (df["protein"] >= 15)]
    elif goal == "fatLoss":
        f = df[(df["cal"] >= 80)  & (df["cal"] <= 350) & (df["protein"] >= 8)]
    else:
        f = df[(df["cal"] >= 150) & (df["cal"] <= 500)]
    if len(f) < 16:
        f = df

    def pick():
        return [{"name": r["name"], "cal": int(r["cal"]), "protein": int(r["protein"]),
                 "carbs": int(r["carbs"]), "fat": int(r["fat"])}
                for r in f.sample(min(4, len(f))).to_dict("records")]

    return {"breakfast": pick(), "lunch": pick(), "dinner": pick(), "snack": pick()}
