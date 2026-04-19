import pandas as pd
import numpy as np

def audit_dataset(df, target_col=None):
    report = {}

    # Basic shape
    report["rows"] = df.shape[0]
    report["columns"] = df.shape[1]

    # Duplicate rows
    duplicate_rows = int(df.duplicated().sum())
    report["duplicate_rows"] = duplicate_rows

    # Missing values
    missing_counts = df.isnull().sum()
    missing_percent = (df.isnull().sum() / len(df)) * 100
    report["missing_counts"] = missing_counts[missing_counts > 0].to_dict()
    report["missing_percent"] = missing_percent[missing_percent > 0].to_dict()
    total_missing = int(df.isnull().sum().sum())

    # Blank string values
    blank_counts = df.astype(str).apply(lambda col: col.str.strip().eq("").sum())
    report["blank_string_counts"] = blank_counts[blank_counts > 0].to_dict()
    total_blank = int(blank_counts.sum())

    # Data types
    report["data_types"] = df.dtypes.astype(str).to_dict()

    # Constant columns
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    report["constant_columns"] = constant_cols

    # Numeric and categorical columns
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    report["numeric_columns"] = numeric_cols
    report["categorical_columns"] = categorical_cols

    # Continuous numeric columns only for outliers
    continuous_numeric_cols = [col for col in numeric_cols if df[col].nunique() > 10]
    report["continuous_numeric_columns"] = continuous_numeric_cols

    # Outlier detection using IQR
    outlier_summary = {}
    total_outliers = 0
    for col in continuous_numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_summary[col] = int(outliers)
        total_outliers += int(outliers)

    report["outlier_counts"] = outlier_summary

    # Class distribution
    imbalance_penalty = 0
    if target_col and target_col in df.columns:
        class_dist = df[target_col].value_counts().to_dict()
        class_percent = (df[target_col].value_counts(normalize=True) * 100).to_dict()
        report["class_distribution"] = class_dist
        report["class_percentage"] = class_percent

        max_class_pct = max(class_percent.values())
        if max_class_pct > 90:
            imbalance_penalty = 15
        elif max_class_pct > 80:
            imbalance_penalty = 10
        elif max_class_pct > 70:
            imbalance_penalty = 5

    # Quality score
    quality_score = 100
    quality_score -= min(20, total_missing * 2)
    quality_score -= min(15, duplicate_rows * 2)
    quality_score -= min(10, total_blank * 2)
    quality_score -= min(15, len(constant_cols) * 5)
    quality_score -= min(15, total_outliers // 50)
    quality_score -= imbalance_penalty

    quality_score = max(0, quality_score)
    report["quality_score"] = quality_score

    return report

def clean_dataset(df):

    df = df.copy()
    cleaning_log = []

    original_shape = df.shape

    # 1. Convert blank strings to null
    for col in df.columns:
        if df[col].dtype == "object":
            blank_count = df[col].astype(str).str.strip().eq("").sum()
            if blank_count > 0:
                df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)
                cleaning_log.append(f"{blank_count} blank values converted to null in '{col}'.")

    # 2. Try converting object columns to numeric (if possible)
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                df[col] = pd.to_numeric(df[col])
                cleaning_log.append(f"Converted '{col}' to numeric.")
            except:
                pass

    # 3. Drop ID-like columns automatically
    for col in df.columns:
        if "id" in col.lower():
            df = df.drop(columns=[col])
            cleaning_log.append(f"Dropped identifier column '{col}'.")

    # 4. Handle missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == "object":
                df[col] = df[col].fillna(df[col].mode()[0])
                cleaning_log.append(f"Filled missing values in '{col}' with mode.")
            else:
                df[col] = df[col].fillna(df[col].median())
                cleaning_log.append(f"Filled missing values in '{col}' with median.")

    # 5. Remove duplicates
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        cleaning_log.append(f"Removed {duplicates} duplicate rows.")

    # 6. Outlier removal (IQR method)
    numeric_cols = [col for col in df.select_dtypes(include=["int64", "float64"]).columns 
                if df[col].nunique() > 10]

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        before = len(df)
        df = df[(df[col] >= lower) & (df[col] <= upper)]
        after = len(df)

        if before != after:
            cleaning_log.append(f"Removed outliers from '{col}' using IQR.")

    final_shape = df.shape
    cleaning_log.append(f"Dataset shape changed from {original_shape} to {final_shape}.")

    return df, cleaning_log