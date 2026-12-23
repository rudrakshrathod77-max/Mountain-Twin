import os
import pandas as pd
import streamlit as st
from core import scoring, twin, dataset as ds

DATA = os.path.join(os.path.dirname(__file__), "data")
st.set_page_config(page_title="AI Mountain Twin", page_icon="⛰️", layout="wide")

comp_raw, treks = scoring.load(DATA)


@st.cache_resource
def get_models():
    d = ds.load(os.path.join(DATA, "world_treks.csv"))
    return d, ds.train(d)


world, models = get_models()

st.title("⛰️ AI Mountain Twin")
st.caption("Trek completion with safety · Trek company comparison · Minor project, IIST AIML")

# ---------------- sidebar: trek + trekker profile ----------------
with st.sidebar:
    st.header("1. Choose trek")
    scope = st.radio("Region", ["India", "World"], horizontal=True)
    pool = world[world["Activity_Type"].isin(["Trek", "Summit Trek"]) & (world["days"] > 0)]
    if scope == "India":
        pool = pool[pool["Country"] == "India"]
    verified_names = set(treks["trek"])
    pool = pool.sort_values("trek")
    labels = [("✅ " if k in verified_names else "") + f"{t} ({c})" for k, t, c in zip(pool["key"], pool["trek"], pool["Country"])]
    default = next((i for i, k in enumerate(pool["key"]) if k == "Bhrigu Lake"), 0)
    pick = st.selectbox("Trek (✅ = operator data verified)", range(len(pool)), index=default, format_func=lambda i: labels[i])
    row = pool.iloc[pick]
    trek_name = row["key"]
    trek, trek_src = ds.to_trek_profile(row, treks)
    if trek_src == "estimated":
        st.caption("Day-by-day altitude profile is estimated from peak height (dataset has no start altitude).")
    st.header("2. Your profile (digital twin)")
    age = st.slider("Age", 12, 70, 24)
    weight = st.slider("Weight (kg)", 35, 130, 68)
    height = st.slider("Height (cm)", 140, 200, 172)
    run5 = st.slider("Time to walk/run 5 km (min)", 25, 60, 40)
    prior = st.slider("Previous treks", 0, 10, 1)
    high = st.checkbox("Slept above 3500 m before")
    weeks = st.slider("Training weeks before trek", 0, 12, 3)
    pack = st.slider("Backpack weight (kg)", 3, 15, 9)
    med = st.checkbox("Heart / lung / BP condition")

me = twin.Trekker(age, weight, height, run5, prior, high, weeks, pack, med)
fit = twin.fitness_index(me)
demand = twin.trek_demand(trek)
baseline = row["success"]
baseline_src = "dataset"
if pd.isna(baseline):
    baseline = ds.predict(models, row["peak_m"], max(row["days"], 1), max(row["km"], 1))["success_pct"]
    baseline_src = "Random Forest estimate"
prob = twin.personal_completion(baseline, fit)
days = twin.simulate(me, trek)

tab1, tab2, tab3, tab5, tab4 = st.tabs(["🏢 Company comparison", "🧍 My trek twin", "🎯 Smart pick", "🗺️ Trek explorer & ML", "📚 Data & method"])

# ---------------- tab 1: comparison ----------------
with tab1:
    sub = comp_raw[comp_raw["trek"] == trek_name]
    st.subheader(f"Who is sasta, badiya, best for {trek_name}?")
    if len(sub) < 2:
        st.warning(f"Only {len(sub)} operator verified for {trek_name} so far. Full 5-operator comparison is done for **Bhrigu Lake**; other treks are being added.")
    inc_ins = st.toggle("Include optional insurance in cost", value=True)
    d = scoring.enrich(sub, inc_ins)
    if len(d):
        wins = scoring.perspectives(d)
        cols = st.columns(len(wins))
        for c, (label, r) in zip(cols, wins.items()):
            val = f"₹{r['all_in_cost']:,.0f}" if "Sasta" in label else (
                f"{r['safety_score']}/10" if "safe" in label else (
                    f"{r['value_index']} pts/₹1000" if "value" in label else f"{r['rating']}★ ({int(r['rating_count'])})"))
            c.metric(label, r["company"], val)

        show = d[["company", "type", "days", "all_in_cost", "cost_per_day", "safety_score", "value_index", "rating", "rating_count"]].rename(columns={
            "company": "Company", "type": "Type", "days": "Days", "all_in_cost": "All-in cost ₹", "cost_per_day": "₹/day",
            "safety_score": "Safety /10", "value_index": "Safety per ₹1000", "rating": "Public rating", "rating_count": "# reviews"})
        st.dataframe(show.sort_values("All-in cost ₹"), hide_index=True, width='stretch')
        st.bar_chart(d.set_index("company")[["all_in_cost"]], horizontal=True)
        st.bar_chart(d.set_index("company")[["safety_score"]], horizontal=True)

        st.markdown("**Your own priorities** (drag to get *your* best):")
        a, b = st.columns(2)
        wp = a.slider("Importance of low price", 0, 10, 4)
        ws = b.slider("Importance of safety", 0, 10, 6)
        rk = scoring.rank(d, wp, ws)
        st.success(f"Best match for these priorities: **{rk.iloc[0]['company']}** ({rk.iloc[0]['match_score']:.0f}/100)")
        st.dataframe(rk[["company", "match_score", "all_in_cost", "safety_score"]].rename(columns={
            "company": "Company", "match_score": "Match /100", "all_in_cost": "All-in ₹", "safety_score": "Safety /10"}),
            hide_index=True, width='stretch')

        who = st.selectbox("Why this safety score? Inspect a company", d["company"])
        r = d[d["company"] == who].iloc[0]
        st.dataframe(scoring.checklist(r), hide_index=True, width='stretch')
        st.caption(f"Notes: {r['notes']}  ·  [Source]({r['source_url']}) · checked {r['retrieved']}")
        st.info("'Not stated' means the operator's page did not mention it, not that it is absent. Safety claims are self-reported by operators.")

# ---------------- tab 2: twin ----------------
with tab2:
    st.subheader(f"Simulating {trek_name} for you")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Your fitness index", f"{fit:.2f}")
    c2.metric("Baseline success rate", f"{baseline:.0f}%", baseline_src)
    c3.metric("Completion chance", f"{prob:.0%}")
    c4.metric("Verdict", twin.verdict(prob))
    df = pd.DataFrame(days)
    st.caption("Completion chance = dataset success rate for this trek, adjusted up/down by YOUR fitness index. Profile: " + ("verified from operator page." if trek_src == "verified" else "estimated."))
    st.dataframe(df, hide_index=True, width='stretch')
    st.line_chart(df.set_index("Day")[["Fatigue end of day (0-100)"]])
    st.line_chart(df.set_index("Day")[["Sleep altitude (m)"]])
    st.markdown("**Risk flags**")
    for lvl, msg in twin.risk_flags(me, trek, fit, days):
        {"High": st.error, "Medium": st.warning, "Low": st.success}[lvl](f"{lvl}: {msg}")
    with st.expander("Personalised training plan"):
        for line in twin.training_plan(me, fit, demand):
            st.write("• " + line)
    st.caption("Decision support only. Does not replace guides, official advisories or medical advice.")

# ---------------- tab 3: smart pick ----------------
with tab3:
    st.subheader("Smart pick: company chosen for YOUR readiness")
    st.write("Lower readiness ⇒ safety matters more, so the app shifts weight from price to safety automatically.")
    sub = comp_raw[comp_raw["trek"] == trek_name]
    if len(sub) < 2:
        st.warning("Need at least 2 verified operators for this trek.")
    else:
        w_safety = round(0.4 + 0.5 * (1 - prob), 2)
        d = scoring.enrich(sub, True)
        rk = scoring.rank(d, 1 - w_safety, w_safety)
        top = rk.iloc[0]
        st.metric("Recommended", top["company"], f"Safety {top['safety_score']}/10 · ₹{top['all_in_cost']:,.0f}")
        st.write(f"Weights used: safety **{w_safety:.0%}**, price **{1 - w_safety:.0%}** (completion chance {prob:.0%}).")
        if prob < 0.5:
            st.error("Readiness is low. Prepare first (see training plan) and avoid the cheapest option without oxygen and daily health checks.")
        st.dataframe(rk[["company", "match_score", "all_in_cost", "safety_score"]], hide_index=True, width='stretch')

# ---------------- explorer + ML ----------------
with tab5:
    st.subheader("Reference dataset: world trek database")
    m = models["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Treks in dataset", len(world))
    k2.metric("Random Forest R² (5-fold CV)", f"{m['rf_r2']:.2f}", f"MAE {m['rf_mae_points']:.1f} pts")
    k3.metric("Logistic Reg. accuracy", f"{m['logreg_accuracy']:.0%}", f"baseline {m['baseline_accuracy']:.0%}")
    k4.metric("Decision Tree difficulty", f"{m['tree_accuracy']:.0%}", f"{m['tree_within_one_level']:.0%} within 1 level")
    st.caption("Success rates in the dataset are curated estimates (rounded, mostly Medium confidence). Models learn that pattern; treat as a baseline prior.")

    st.markdown("**Recommend treks for my profile**")
    target = st.slider("Minimum completion chance I want", 50, 99, 85)
    maxd = st.slider("Max days", 1, 20, 8)
    cand = world[world["Activity_Type"].isin(["Trek", "Summit Trek"]) & world["success"].notna() & (world["days"].between(1, maxd))].copy()
    if scope == "India":
        cand = cand[cand["Country"] == "India"]
    cand["Your completion %"] = (cand["success"].apply(lambda b: twin.personal_completion(b, fit)) * 100).round(0)
    rec = cand[cand["Your completion %"] >= target].sort_values(["peak_m"], ascending=False).head(15)
    st.dataframe(rec[["trek", "Country", "state", "Difficulty", "days", "km", "peak_m", "season", "success", "Your completion %"]].rename(columns={
        "trek": "Trek", "state": "State", "days": "Days", "km": "km", "peak_m": "Peak m", "season": "Best season", "success": "Dataset success %"}),
        hide_index=True, width="stretch")
    st.caption("Sorted by highest altitude among treks you are likely to complete (most rewarding within your ability).")

    st.markdown("**Try the Difficulty Predictor (Decision Tree + Random Forest)**")
    a, b, c = st.columns(3)
    pm = a.number_input("Max altitude (m)", 500, 6500, int(row["peak_m"]))
    pd_ = b.number_input("Days", 1, 30, int(max(row["days"], 1)))
    pk = c.number_input("Distance (km)", 1, 300, int(max(row["km"], 1)))
    pr = ds.predict(models, pm, pd_, pk)
    st.write(f"Predicted difficulty: **{pr['difficulty']}** · predicted success rate: **{pr['success_pct']:.0f}%** · P(success ≥ 80%): **{pr['p_success_ge80']:.0%}**")

    st.markdown("**Altitude vs success rate (treks)**")
    sc = world[world["Activity_Type"].isin(["Trek", "Summit Trek"]) & world["success"].notna()]
    st.scatter_chart(sc, x="peak_m", y="success", color="diff4", size=None)

    st.markdown("**Cross-check: dataset vs operator pages**")
    xs = []
    for _, v in treks.iterrows():
        w = world[world["key"] == v["trek"]]
        if len(w):
            w = w.iloc[0]
            xs.append({"Trek": v["trek"], "Days (operator / dataset)": f"{v['days']} / {w['days']}",
                       "km (operator / dataset)": f"{v['distance_km']} / {w['km']}",
                       "Max alt m (operator / dataset)": f"{round(v['max_alt_ft'] * 0.3048)} / {w['peak_m']}"})
    st.dataframe(pd.DataFrame(xs), hide_index=True, width="stretch")
    st.caption("Small mismatches (e.g. Beas Kund 4 days vs 3) show why every number needs a source.")

# ---------------- tab 4: method ----------------
with tab4:
    st.subheader("How it works")
    st.markdown("""
- **All-in cost** = base fee + GST + transport not included + insurance (mandatory always, optional if toggled).
- **Safety score** = weighted checklist of what the operator *publicly states* (weights below), scaled to 10.
- **Best value** = safety score per ₹1000.
- **Twin** = rule-based fitness index → completion chance (logistic) + day-by-day fatigue & altitude-sickness rules.
- **ML (trained on world_treks_combined.csv, 5-fold CV):** Decision Tree → difficulty, Random Forest → success rate, Logistic Regression → P(success ≥ 80%). Personal completion chance = dataset baseline adjusted by your fitness index (rule-based).\n- Limitation: dataset success rates are curated estimates, not logged outcomes. Real labelled trekker outcomes are the next data to collect.
""")
    w = pd.DataFrame([{"Item": lab, "Weight": wt} for _, (wt, lab) in scoring.SAFETY_WEIGHTS.items()])
    st.dataframe(w, hide_index=True)
    st.markdown("**Raw verified data**")
    st.dataframe(comp_raw, hide_index=True)
    st.markdown("**Trek data** (items marked VERIFY are approximate)")
    st.dataframe(treks, hide_index=True)
