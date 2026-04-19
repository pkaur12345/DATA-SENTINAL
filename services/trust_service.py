# ✅ Weights extracted as constants — easy to tune
WEIGHTS = {
    "data_quality": 0.25,
    "numeric_drift": 0.25,
    "categorical_drift": 0.20,
    "model_performance": 0.30
}

# ✅ Thresholds extracted as constants
PSI_CRITICAL = 0.25
PSI_WARNING = 0.10
JS_CRITICAL = 0.15


def calculate_trust_score(
    quality_score,
    psi_results,
    categorical_drift_results,
    model_metrics
):
    breakdown = {}

    # 1. Data Quality
    dq_score = float(quality_score)
    breakdown["data_quality"] = dq_score

    # 2. Numeric Drift (PSI)
    drift_penalty = 0
    for col, psi in psi_results.items():
        if psi > PSI_CRITICAL:
            drift_penalty += 10
        elif psi > PSI_WARNING:
            drift_penalty += 5

    drift_score = float(max(0, 100 - drift_penalty))
    breakdown["numeric_drift"] = drift_score

    # 3. Categorical Drift (JS)
    cat_penalty = 0
    for col, js in categorical_drift_results.items():
        if js > JS_CRITICAL:
            cat_penalty += 10

    cat_score = float(max(0, 100 - cat_penalty))
    breakdown["categorical_drift"] = cat_score

    # 4. Model Performance
    f1 = model_metrics.get("f1_score", 0)
    model_score = float(f1 * 100)
    breakdown["model_performance"] = model_score

    # Final weighted trust score
    trust_score = (
        WEIGHTS["data_quality"] * dq_score +
        WEIGHTS["numeric_drift"] * drift_score +
        WEIGHTS["categorical_drift"] * cat_score +
        WEIGHTS["model_performance"] * model_score
    )

    # Trust level
    if trust_score >= 80:
        trust_level = "HIGH"
        recommendation = "System stable. No action needed."
    elif trust_score >= 60:
        trust_level = "MEDIUM"
        recommendation = "Monitor system. Minor drift detected."
    else:
        trust_level = "LOW"
        recommendation = "Retraining recommended due to significant drift."

    return {
        "trust_score": round(trust_score, 2),
        "trust_level": trust_level,
        "recommendation": recommendation,
        "breakdown": breakdown
    }