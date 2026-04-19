import numpy as np
import pandas as pd


def inject_drift(df):
    df = df.copy()
    np.random.seed(42)

    for col in df.columns:

        # ── CONTINUOUS NUMERIC (e.g. age, bmi, charges) ──
        if df[col].dtype in ["float64", "int64"] and df[col].nunique() > 10:
            idx = df.sample(frac=0.5, random_state=42).index

            # Shift mean upward + add noise
            shift = df[col].std() * 0.5
            noise = np.random.normal(0, df[col].std() * 0.1, size=len(idx))
            df.loc[idx, col] = df.loc[idx, col] + shift + noise

            # Clip to prevent unrealistic values going below 0
            if df[col].min() >= 0:
                df[col] = df[col].clip(lower=0)

        # ── BINARY NUMERIC (e.g. children: 0,1,2 or flags) ──
        elif df[col].dtype in ["float64", "int64"] and df[col].nunique() <= 10:
            idx = df.sample(frac=0.2, random_state=42).index
            unique_vals = df[col].unique()
            df.loc[idx, col] = np.random.choice(unique_vals, size=len(idx))

        # ── CATEGORICAL (e.g. sex, region, smoker) ──
        elif df[col].dtype == "object":
            dominant = df[col].mode()[0]
            idx = df.sample(frac=0.3, random_state=42).index
            df.loc[idx, col] = dominant

    return df