"""Digital twin: rule-based readiness, day-by-day simulation, risk flags.

Deliberately transparent rules (no fake-trained ML) until labelled data exists.
Altitude guidance: Wilderness Medical Society / common AMS rule of thumb -
above ~3000 m, sleeping altitude should rise <= ~500 m per day.
"""
import math
from dataclasses import dataclass

FT_TO_M = 0.3048


@dataclass
class Trekker:
    age: int
    weight_kg: float
    height_cm: float
    run_5km_min: float      # time to cover 5 km at a brisk pace
    prior_treks: int
    prior_high_alt: bool    # slept above 3500 m before
    training_weeks: int
    pack_kg: float
    medical_flag: bool = False   # heart/lung/BP condition


def bmi(t: Trekker) -> float:
    return t.weight_kg / ((t.height_cm / 100) ** 2)


def fitness_index(t: Trekker) -> float:
    """0..1 from endurance, experience, training, with penalties."""
    endurance = min(1, max(0, (55 - t.run_5km_min) / 25))        # 30 min ->1, 55 min ->0
    exp = min(1, t.prior_treks / 5) * 0.7 + (0.3 if t.prior_high_alt else 0)
    train = min(1, t.training_weeks / 8)
    f = 0.5 * endurance + 0.25 * exp + 0.25 * train
    b = bmi(t)
    if b > 27:
        f -= min(0.15, (b - 27) * 0.02)
    elif b < 18:
        f -= 0.05
    if t.age > 50:
        f -= min(0.15, (t.age - 50) * 0.01)
    load = t.pack_kg / t.weight_kg
    if load > 0.15:
        f -= min(0.15, (load - 0.15) * 1.0)
    return max(0.0, min(1.0, f))


def trek_demand(trek: dict) -> float:
    """0..1 how demanding the trek is (altitude, daily load, gain)."""
    alt = min(1, max(0, (trek["max_alt_ft"] * FT_TO_M - 3000) / 2500))
    km_day = min(1, trek["distance_km"] / trek["days"] / 10)
    gain = min(1, trek["elevation_gain_ft"] * FT_TO_M / 1800)
    return 0.45 * alt + 0.25 * km_day + 0.30 * gain


def completion_probability(fit: float, demand: float) -> float:
    return 1 / (1 + math.exp(-7 * (fit - demand - 0.05)))


def simulate(t: Trekker, trek: dict) -> list:
    fit = fitness_index(t)
    d = int(trek["days"])
    km = trek["distance_km"] / d
    gain_m_day = trek["elevation_gain_ft"] * FT_TO_M / d
    start = trek["start_alt_ft"] * FT_TO_M
    top = trek["max_alt_ft"] * FT_TO_M
    fatigue, prev_sleep, out = 15.0, start, []
    for i in range(d):
        sleep = start + (top - start) * (i + 1) / d if i < d - 1 else start + (top - start) * 0.6
        ascent = sleep - prev_sleep
        load = 1 + t.pack_kg / t.weight_kg * 2
        effort = (km * 2.2 + gain_m_day * 0.018) * load * (1.25 - fit * 0.6)
        fatigue = min(100.0, fatigue + effort)
        # AMS risk
        pts = 0
        if sleep > 3000 and ascent > 500: pts += 2
        elif sleep > 3000 and ascent > 350: pts += 1
        if sleep > 3800: pts += 1
        if not t.prior_high_alt and sleep > 3500: pts += 1
        if fit < 0.4: pts += 1
        if t.medical_flag: pts += 2
        ams = "High" if pts >= 4 else "Medium" if pts >= 2 else "Low"
        out.append({"Day": i + 1, "Sleep altitude (m)": round(sleep), "Ascent vs last camp (m)": round(ascent),
                    "Walk (km)": round(km, 1), "Fatigue end of day (0-100)": round(fatigue),
                    "AMS risk": ams})
        fatigue = max(10, fatigue - (35 + fit * 25))  # overnight recovery
        prev_sleep = sleep
    return out


def risk_flags(t: Trekker, trek: dict, fit: float, days: list) -> list:
    flags = []
    if t.medical_flag:
        flags.append(("High", "Declared heart/lung/BP condition: get a doctor's clearance before booking any high-altitude trek."))
    if any(r["AMS risk"] == "High" for r in days):
        flags.append(("High", "High altitude-sickness risk on at least one day. Prefer an itinerary with a buffer/acclimatisation day."))
    if max(r["Fatigue end of day (0-100)"] for r in days) >= 85:
        flags.append(("High", "Very high fatigue peak: build endurance first or choose an easier trek."))
    elif max(r["Fatigue end of day (0-100)"] for r in days) >= 65:
        flags.append(("Medium", "Noticeable fatigue build-up: consider offloading the backpack."))
    if t.pack_kg / t.weight_kg > 0.15:
        flags.append(("Medium", f"Pack is {t.pack_kg / t.weight_kg:.0%} of body weight (aim <= 15%) - offload or reduce."))
    if t.training_weeks < 4:
        flags.append(("Medium", "Under 4 weeks of training: start a structured plan."))
    if not t.prior_high_alt and trek["max_alt_ft"] * FT_TO_M > 3800:
        flags.append(("Medium", "First time above 3500 m: hydrate well, ascend slowly, report headache/nausea immediately."))
    if not flags:
        flags.append(("Low", "No major risk flags from the inputs provided."))
    return flags


def training_plan(t: Trekker, fit: float, demand: float) -> list:
    gap = max(0, demand + 0.05 - fit)
    weeks = 4 if gap < 0.1 else 6 if gap < 0.25 else 8
    return [
        f"Plan length: {weeks} weeks (readiness gap {gap:.2f}).",
        "3x/week: brisk walk or run 30-45 min; build to 5 km under 35 min.",
        "2x/week: stair climbing / hill walks with pack, add 1 kg every week up to your trek load.",
        "1x/week: long hike 2-3 hours on a weekend.",
        "Daily: 10 min leg strength (squats, lunges, step-ups) + 5 min stretching.",
        "Last week: taper, hydrate, sleep 7-8 h.",
    ]


def verdict(p: float) -> str:
    return "Ready" if p >= 0.75 else "Ready with preparation" if p >= 0.5 else "Not ready yet"


def personal_completion(baseline_pct, fit: float):
    """Blend dataset baseline (population success rate) with the trekker's fitness.
    logit(p) = logit(baseline) + 6*(fit-0.5): average fitness keeps the baseline."""
    b = min(0.995, max(0.005, baseline_pct / 100))
    z = math.log(b / (1 - b)) + 6 * (fit - 0.5)
    return 1 / (1 + math.exp(-z))
