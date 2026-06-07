"""
insights.py
───────────
Derive and print actionable insights from a cleaned DataFrame.
"""

import pandas as pd
import numpy as np


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Extended descriptive statistics including skewness and kurtosis."""
    num = df.select_dtypes(include='number')
    stats = num.describe().T
    stats['skewness'] = num.skew()
    stats['kurtosis'] = num.kurt()
    print("\n── Extended Summary Statistics ─────────────────────────")
    print(stats.round(3))
    return stats


def top_categories(df: pd.DataFrame, column: str, n: int = 10) -> pd.Series:
    """Return value counts for the top-n categories in a column."""
    counts = df[column].value_counts().head(n)
    print(f"\n── Top {n} values in '{column}' ─────────────────────────")
    print(counts.to_string())
    return counts


def correlation_with_target(df: pd.DataFrame, target_col: str) -> pd.Series:
    """Pearson correlation of every numeric feature with the target."""
    num = df.select_dtypes(include='number')
    corr = num.corrwith(df[target_col]).sort_values(key=abs, ascending=False)
    print(f"\n── Correlation with target '{target_col}' ───────────────")
    print(corr.round(4))
    return corr


def detect_skewed_features(df: pd.DataFrame, threshold: float = 1.0) -> list:
    """Flag numeric columns with |skewness| > threshold."""
    num = df.select_dtypes(include='number')
    skewed = num.skew().abs()
    flagged = skewed[skewed > threshold].index.tolist()
    print(f"\n── Skewed features (|skew| > {threshold}) ───────────────────")
    if flagged:
        for col in flagged:
            print(f"  {col}: skew = {num[col].skew():.3f}")
    else:
        print("  None found.")
    return flagged


def time_series_trend(df: pd.DataFrame, date_col: str, value_col: str, freq: str = 'M') -> pd.Series:
    """
    Resample a time-series column and compute rolling mean.
    Returns the resampled series.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    ts = df.set_index(date_col)[value_col].resample(freq).sum()
    print(f"\n── Time Series ({value_col}, freq={freq}) ────────────────")
    print(ts.tail(12))
    return ts


def generate_text_report(df: pd.DataFrame, output_file: str = "analysis_report.txt") -> None:
    """Write a plain-text summary report to disk."""
    lines = [
        "=" * 60,
        "        DATA ANALYSIS REPORT",
        "=" * 60,
        f"\nDataset shape : {df.shape[0]} rows × {df.shape[1]} columns",
        f"Total nulls   : {df.isnull().sum().sum()}",
        f"Duplicates    : {df.duplicated().sum()}",
        "\n── Column Summary ──────────────────────────────────────",
    ]
    for col in df.columns:
        null_pct = df[col].isnull().mean() * 100
        if pd.api.types.is_numeric_dtype(df[col]):
            lines.append(f"  {col:<30} numeric  | mean={df[col].mean():.2f} | null={null_pct:.1f}%")
        else:
            top = df[col].value_counts().index[0] if not df[col].empty else "N/A"
            lines.append(f"  {col:<30} category | top='{top}' | null={null_pct:.1f}%")

    report = "\n".join(lines)
    with open(output_file, "w") as f:
        f.write(report)
    print(f"\n[INFO] Text report saved → {output_file}")
