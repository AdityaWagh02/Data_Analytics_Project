"""
data_cleaning.py
────────────────
Functions to load and clean a raw dataset before analysis.
"""

import pandas as pd
import numpy as np


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load CSV from disk and print a quick summary."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded '{filepath}': {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def audit_dataframe(df: pd.DataFrame) -> None:
    """Print a comprehensive audit: dtypes, nulls, duplicates, sample."""
    print("\n── Audit Report ────────────────────────────────────────")
    print(f"Shape       : {df.shape}")
    print(f"Duplicates  : {df.duplicated().sum()}")
    print("\nColumn dtypes & null counts:")
    audit = pd.DataFrame({"dtype": df.dtypes, "nulls": df.isnull().sum(), "null_%": (df.isnull().mean() * 100).round(2)})
    print(audit)
    print("\nSample rows:")
    print(df.head(3))


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Removed {before - len(df)} duplicate rows.")
    return df


def fill_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Fill missing values column-by-column.
    Numeric  → median or mean (controlled by `strategy`).
    Object   → mode (most frequent value).
    """
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_val = df[col].median() if strategy == "median" else df[col].mean()
        else:
            fill_val = df[col].mode()[0]
        df[col] = df[col].fillna(fill_val)
        print(f"  Filled {n_missing} nulls in '{col}' with {fill_val!r}")
    return df


def remove_outliers_iqr(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Remove rows where any specified numeric column is an IQR outlier."""
    before = len(df)
    for col in columns:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
    print(f"[INFO] Outlier removal: {before - len(df)} rows dropped, {len(df)} remaining.")
    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names and replace spaces / special chars with underscores."""
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r'[^a-z0-9]+', '_', regex=True)
                  .str.strip('_')
    )
    return df
