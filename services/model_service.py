import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

def detect_target_column(df):

    if "Churn" in df.columns:
        return "Churn"

    # pick column with least unique values (likely target)
    return min(df.columns, key=lambda col: df[col].nunique())

def train_model(df):

    model_df = df.copy()

    # Encode categorical
    from sklearn.preprocessing import LabelEncoder
    for col in model_df.select_dtypes(include="object").columns:
        model_df[col] = LabelEncoder().fit_transform(model_df[col].astype(str))

    # detect target
    target_col = detect_target_column(model_df)

    X = model_df.drop(columns=[target_col])
    y = model_df[target_col]

    # 🔥 make target safe (classification only)
    if y.dtype != "object" and y.nunique() > 10:
        y = (y > y.median()).astype(int)

    from sklearn.model_selection import train_test_split

    # 🔥 SAFE SPLIT (no crash)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    from xgboost import XGBClassifier
    model = XGBClassifier()

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    from sklearn.metrics import f1_score
    f1 = f1_score(y_test, preds, average="weighted")

    return model, f1