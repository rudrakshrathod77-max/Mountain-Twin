"""World trek reference dataset + the three ML models from the project plan.

NOTE: 'Summit Success Rate' in the dataset is a curated estimate (rounded values,
Data_Confidence mostly Medium), so models learn the *dataset's* pattern. Treat the
output as a baseline prior, not measured ground truth.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score
from sklearn.tree import DecisionTreeClassifier

FT = 0.3048
DIFF_MAP = {"Easy": "Easy", "Easy-Moderate": "Easy", "Moderate": "Moderate", "Moderate-Difficult": "Hard",
            "Moderate-Hard": "Hard", "Difficult": "Hard", "Hard": "Hard", "Extreme": "Extreme"}
DIFF_ORDER = ["Easy", "Moderate", "Hard", "Extreme"]


def load(path):
    d = pd.read_csv(path)
    d = d.rename(columns={"Mountain/Peak Name": "peak", "Peak Height (m)": "peak_m", "Trek Name": "trek",
                          "Duration (days)": "days", "Distance (km)": "km", "Summit Success Rate": "success",
                          "Number of Expeditions": "expeditions", "Best Season": "season",
                          "State/Province": "state", "Climbing Permit Required": "permit"})
    d["diff4"] = d["Difficulty"].map(DIFF_MAP)
    d["key"] = d["trek"].str.replace(r"\s+Trek$", "", regex=True).str.strip()
    d["km_per_day"] = np.where(d["days"] > 0, d["km"] / d["days"].clip(lower=1), 0)
    d["permit_flag"] = (d["permit"] == "Yes").astype(int)
    return d


def usable(d):
    """Rows that make sense for trekking models: have days, distance and success rate."""
    u = d[(d["days"] > 0) & (d["km"] > 0) & d["success"].notna() & (d["km"] < 1000) & (d["days"] < 100)]
    return u.reset_index(drop=True)


def features(df):
    act = df["Activity_Type"] if "Activity_Type" in df else None
    X = pd.DataFrame({"peak_m": df["peak_m"], "days": df["days"], "km": df["km"],
                      "km_per_day": df["km_per_day"], "permit": df["permit_flag"]})
    return X


def train(d):
    u = usable(d)
    X = features(u)
    kf = KFold(5, shuffle=True, random_state=0)

    tree = DecisionTreeClassifier(max_depth=4, random_state=0)
    pred = cross_val_predict(tree, X, u["diff4"], cv=kf)
    off_by_one = np.mean([abs(DIFF_ORDER.index(a) - DIFF_ORDER.index(b)) <= 1 for a, b in zip(pred, u["diff4"])])
    tree.fit(X, u["diff4"])

    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0)
    rp = cross_val_predict(rf, X, u["success"], cv=kf)
    rf.fit(X, u["success"])

    ylog = (u["success"] >= 80).astype(int)
    lr = LogisticRegression(max_iter=2000)
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lp = cross_val_predict(lr, X, ylog, cv=kf)
    lr.fit(X, ylog)

    metrics = {
        "rows_used": len(u),
        "tree_accuracy": accuracy_score(u["diff4"], pred),
        "tree_within_one_level": off_by_one,
        "rf_r2": r2_score(u["success"], rp),
        "rf_mae_points": mean_absolute_error(u["success"], rp),
        "logreg_accuracy": accuracy_score(ylog, lp),
        "baseline_accuracy": max(ylog.mean(), 1 - ylog.mean()),
    }
    return {"tree": tree, "rf": rf, "lr": lr, "metrics": metrics, "cols": list(X.columns)}


def predict(models, peak_m, days, km, permit=0):
    X = pd.DataFrame([{"peak_m": peak_m, "days": days, "km": km, "km_per_day": km / max(days, 1), "permit": permit}])
    return {"difficulty": models["tree"].predict(X)[0],
            "success_pct": float(np.clip(models["rf"].predict(X)[0], 0, 100)),
            "p_success_ge80": float(models["lr"].predict_proba(X)[0, 1])}


def to_trek_profile(row, verified: pd.DataFrame):
    """Trek dict for the twin. Verified operator-page profile wins; otherwise ESTIMATE."""
    v = verified[verified["trek"] == row["key"]]
    if len(v):
        r = v.iloc[0]
        return {"days": int(r["days"]), "distance_km": float(r["distance_km"]), "start_alt_ft": float(r["start_alt_ft"]),
                "max_alt_ft": float(r["max_alt_ft"]), "elevation_gain_ft": float(r["elevation_gain_ft"])}, "verified"
    peak = float(row["peak_m"])
    start = max(0.5 * peak, peak - 1800)
    gain_ft = (peak - start) / FT * 1.15
    return {"days": int(max(row["days"], 1)), "distance_km": float(max(row["km"], 1)), "start_alt_ft": start / FT,
            "max_alt_ft": peak / FT, "elevation_gain_ft": gain_ft}, "estimated"
