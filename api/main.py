from fastapi import FastAPI, UploadFile
import pandas as pd
import numpy as np  # ✅ ADDED - was missing, needed for convert_numpy
import io           # ✅ ADDED - needed for BytesIO
import traceback    # ✅ ADDED - better error logging

# services
from services.data_quality import audit_dataset, clean_dataset
from services.model_service import train_model
from services.drift_service import detect_drift
from services.drift_injection import inject_drift
from services.trust_service import calculate_trust_score

app = FastAPI()

def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

@app.post("/analyze")
async def analyze(file: UploadFile):
    try:
        if not file.filename.endswith(".csv"):
            return {"error": "Only CSV files are supported"}

        # ✅ FIXED - proper async file reading
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        audit = audit_dataset(df)
        df, cleaning_log = clean_dataset(df)
        df = df.dropna()

        # ✅ FIXED - cur is the remaining 30%, not a copy of ref
        ref = df.sample(frac=0.7, random_state=42)
        cur = df.drop(ref.index)
        cur = inject_drift(cur)

        model, f1 = train_model(df)
        drift = detect_drift(ref, cur)

        psi_results = {
            col: drift[col]["psi"]
            for col in drift
            if drift[col]["type"] == "numeric"
        }

        categorical_drift_results = {
            col: drift[col]["js_divergence"]
            for col in drift
            if drift[col]["type"] == "categorical"
        }

        trust = calculate_trust_score(
            quality_score=audit.get("quality_score", 80),
            psi_results=psi_results,
            categorical_drift_results=categorical_drift_results,
            model_metrics={"f1_score": f1}
        )

        # ✅ FIXED - convert_numpy applied to return value
        return convert_numpy({
            "audit": audit,
            "cleaning_log": cleaning_log,
            "f1_score": round(f1, 4),
            "drift": drift,
            "trust": trust
        })

    except Exception as e:
        return {"error": str(e), "detail": traceback.format_exc()}