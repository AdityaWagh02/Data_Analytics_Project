"""
main.py
───────
End-to-end Data Analysis & Visualization pipeline.

Steps:
  1. Load data  (Titanic dataset by default — no file required)
  2. Audit & clean
  3. Derive insights
  4. Plot visualizations / dashboards
  5. Save text report

Run:
    python main.py
"""

import pandas as pd
import seaborn as sns

from data_cleaning  import (audit_dataframe, drop_duplicates,
                             fill_missing_values, standardize_column_names)
from visualization  import (distribution_plot, correlation_heatmap,
                             bar_chart, pie_chart, boxplot, scatter_plot)
from insights       import (summary_statistics, top_categories,
                             correlation_with_target, detect_skewed_features,
                             generate_text_report)


def main():
    # ── 1. Load data ──────────────────────────────────────────────────────────
    # Using Seaborn's built-in Titanic dataset as a convenient default.
    # To use your own CSV, comment the line below and uncomment the next:
    #   df = pd.read_csv("your_data.csv")
    df = sns.load_dataset("titanic")
    print("[INFO] Using built-in Titanic dataset.")

    # ── 2. Audit & clean ──────────────────────────────────────────────────────
    audit_dataframe(df)
    df = standardize_column_names(df)
    df = drop_duplicates(df)
    df = fill_missing_values(df, strategy="median")

    # ── 3. Insights ───────────────────────────────────────────────────────────
    summary_statistics(df)
    top_categories(df, "pclass")
    top_categories(df, "embark_town")
    correlation_with_target(df, "survived")
    detect_skewed_features(df, threshold=1.0)
    generate_text_report(df, "analysis_report.txt")

    # ── 4. Visualizations ─────────────────────────────────────────────────────
    print("\n[INFO] Generating charts (close each window to continue)...")

    distribution_plot(df, "age")
    distribution_plot(df, "fare")
    correlation_heatmap(df)
    bar_chart(df, "pclass", "fare", title="Total Fare by Passenger Class")
    pie_chart(df, "sex",  title="Gender Distribution")
    pie_chart(df, "survived", title="Survival Rate")
    boxplot(df, "pclass", "age")
    scatter_plot(df, "age", "fare", hue_col="survived")

    print("\n[INFO] All charts saved as PNG files in the current directory.")


if __name__ == "__main__":
    main()
