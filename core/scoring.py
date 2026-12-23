"""Company comparison: cost + transparent safety rubric + ranking perspectives."""
import pandas as pd

# Safety rubric: each item is "is it publicly stated on the operator's own page?"
# Weights are explicit so the coordinator can challenge/change them.
SAFETY_WEIGHTS = {
    "vitals_checks": (2.0, "Daily SpO2/pulse/BP checks"),
    "oxygen": (2.0, "Oxygen cylinder with group"),
    "medical_kit": (1.0, "Medical / first-aid kit"),
    "leader_certified": (1.5, "Certified / medically trained trek leader"),
    "evac_plan": (1.5, "Evacuation plan / stretcher / rescue route"),
    "comms": (0.5, "Radio / satellite communication"),
    "group_ratio_stated": (1.0, "Group size / leader ratio stated"),
    "itinerary_ok": (1.0, "Itinerary >= 4 days (acclimatisation)"),
    "insurance_mandatory": (0.5, "Insurance mandatory"),
}


def load(data_dir):
    comp = pd.read_csv(f"{data_dir}/companies.csv")
    treks = pd.read_csv(f"{data_dir}/treks.csv")
    return comp, treks


def enrich(df: pd.DataFrame, include_optional_insurance: bool = True) -> pd.DataFrame:
    d = df.copy()
    d["itinerary_ok"] = (d["days"] >= 4).astype(float)
    ins = d["insurance_cost"].where(
        (d["insurance_mandatory"] == 1) | include_optional_insurance, 0
    )
    d["all_in_cost"] = (d["base_fee"] * (1 + d["gst_pct"] / 100) + d["transport_extra"] + ins).round(0)
    total_w = sum(w for w, _ in SAFETY_WEIGHTS.values())
    d["safety_score"] = sum(d[k].astype(float) * w for k, (w, _) in SAFETY_WEIGHTS.items())
    d["safety_score"] = (d["safety_score"] / total_w * 10).round(1)
    d["cost_per_day"] = (d["all_in_cost"] / d["days"]).round(0)
    # value = safety points you get per Rs 1000 spent
    d["value_index"] = (d["safety_score"] / (d["all_in_cost"] / 1000)).round(2)
    return d


def _minmax(s: pd.Series, invert=False) -> pd.Series:
    if s.max() == s.min():
        return pd.Series(0.5, index=s.index)
    n = (s - s.min()) / (s.max() - s.min())
    return 1 - n if invert else n


def rank(d: pd.DataFrame, w_price: float, w_safety: float) -> pd.DataFrame:
    d = d.copy()
    tot = (w_price + w_safety) or 1
    d["match_score"] = (
        (w_price * _minmax(d["all_in_cost"], invert=True) + w_safety * _minmax(d["safety_score"])) / tot * 100
    ).round(0)
    return d.sort_values("match_score", ascending=False)


def perspectives(d: pd.DataFrame) -> dict:
    """Winner of each simple perspective (ties broken by the other metric)."""
    out = {}
    out["Sasta (cheapest all-in)"] = d.sort_values(["all_in_cost", "safety_score"], ascending=[True, False]).iloc[0]
    out["Sabse safe (best safety score)"] = d.sort_values(["safety_score", "all_in_cost"], ascending=[False, True]).iloc[0]
    out["Best value (safety per Rs)"] = d.sort_values("value_index", ascending=False).iloc[0]
    rated = d.dropna(subset=["rating"])
    if len(rated):
        out["Best public rating"] = rated.sort_values(["rating", "rating_count"], ascending=False).iloc[0]
    return out


def checklist(row: pd.Series) -> pd.DataFrame:
    rows = []
    for k, (w, label) in SAFETY_WEIGHTS.items():
        v = float(row[k])
        rows.append({"Safety item": label, "Weight": w, "Stated?": "Yes" if v == 1 else ("Partial" if v > 0 else "Not stated")})
    return pd.DataFrame(rows)
