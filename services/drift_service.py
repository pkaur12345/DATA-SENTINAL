import numpy as np
from scipy.stats import ks_2samp, entropy


def calculate_psi(expected, actual, bins=10):
    expected_perc, bin_edges = np.histogram(expected, bins=bins)
    actual_perc, _ = np.histogram(actual, bins=bin_edges)

    expected_perc = expected_perc / len(expected)
    actual_perc = actual_perc / len(actual)

    psi = np.sum(
        (actual_perc - expected_perc) *
        np.log((actual_perc + 1e-5) / (expected_perc + 1e-5))
    )
    return float(psi)  # ✅ native float, not numpy


def calculate_js_divergence(p, q):
    p = p / np.sum(p)
    q = q / np.sum(q)
    m = (p + q) / 2
    return float(0.5 * (entropy(p, m) + entropy(q, m)))  # ✅ native float


def detect_drift(ref, cur):
    results = {}

    for col in ref.columns:

        # NUMERIC
        if ref[col].dtype != "object":
            psi = calculate_psi(ref[col], cur[col])
            _, ks_p = ks_2samp(ref[col], cur[col])

            results[col] = {
                "type": "numeric",
                "psi": round(psi, 4),
                "ks_p_value": round(float(ks_p), 4),  # ✅ native float
                "drift_detected": bool(psi > 0.2 or ks_p < 0.05)  # ✅ native bool
            }

        # CATEGORICAL
        else:
            ref_counts = ref[col].value_counts(normalize=True)
            cur_counts = cur[col].value_counts(normalize=True)

            categories = list(set(ref_counts.index) | set(cur_counts.index))
            p = np.array([ref_counts.get(cat, 0) for cat in categories])
            q = np.array([cur_counts.get(cat, 0) for cat in categories])

            js = calculate_js_divergence(p, q)

            results[col] = {
                "type": "categorical",
                "js_divergence": round(js, 4),
                "drift_detected": bool(js > 0.15)  # ✅ native bool
            }

    return results