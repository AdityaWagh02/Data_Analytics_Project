"""
visualization.py
────────────────
A library of reusable chart functions for data analysis dashboards.
Each function saves the chart as a PNG and also calls plt.show().
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Global style ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGSIZE_DEFAULT = (10, 6)


def distribution_plot(df: pd.DataFrame, column: str) -> None:
    """Histogram + KDE for a single numeric column."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(df[column].dropna(), bins=30, color='steelblue', edgecolor='white')
    axes[0].set_title(f"Histogram — {column}")
    axes[0].set_xlabel(column)
    axes[0].set_ylabel("Frequency")

    df[column].dropna().plot(kind='kde', ax=axes[1], color='steelblue')
    axes[1].set_title(f"KDE — {column}")
    axes[1].set_xlabel(column)
    plt.suptitle(f"Distribution of {column}", fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"dist_{column}.png", dpi=150)
    plt.show()


def correlation_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of Pearson correlations between all numeric columns."""
    num_df = df.select_dtypes(include='number')
    corr   = num_df.corr()
    mask   = np.triu(np.ones_like(corr, dtype=bool))

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Correlation Heatmap", fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.show()


def bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> None:
    """Vertical bar chart of an aggregated numeric column by a category."""
    fig, ax = plt.subplots(figsize=FIGSIZE_DEFAULT)
    grouped = df.groupby(x_col)[y_col].sum().sort_values(ascending=False)
    bars = ax.bar(grouped.index, grouped.values, color=sns.color_palette("muted", len(grouped)))
    ax.bar_label(bars, fmt='%.0f', padding=3)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{y_col} by {x_col}", fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(f"bar_{x_col}_{y_col}.png", dpi=150)
    plt.show()


def line_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> None:
    """Line chart — ideal for time-series trends."""
    plt.figure(figsize=FIGSIZE_DEFAULT)
    plt.plot(df[x_col], df[y_col], marker='o', linewidth=2, color='steelblue')
    plt.fill_between(df[x_col], df[y_col], alpha=0.15, color='steelblue')
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title or f"{y_col} over {x_col}", fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"line_{x_col}_{y_col}.png", dpi=150)
    plt.show()


def pie_chart(df: pd.DataFrame, column: str, title: str = "") -> None:
    """Pie chart showing category proportions."""
    counts = df[column].value_counts()
    plt.figure(figsize=(8, 8))
    plt.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
            startangle=140, colors=sns.color_palette("pastel", len(counts)))
    plt.title(title or f"Distribution of {column}", fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"pie_{column}.png", dpi=150)
    plt.show()


def boxplot(df: pd.DataFrame, x_col: str, y_col: str) -> None:
    """Box plot to compare a numeric column across categories."""
    plt.figure(figsize=FIGSIZE_DEFAULT)
    sns.boxplot(data=df, x=x_col, y=y_col, palette="muted")
    plt.title(f"{y_col} distribution by {x_col}", fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(f"box_{x_col}_{y_col}.png", dpi=150)
    plt.show()


def scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, hue_col: str = None) -> None:
    """Scatter plot with optional color grouping."""
    plt.figure(figsize=FIGSIZE_DEFAULT)
    sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, alpha=0.7, palette="muted")
    plt.title(f"{y_col} vs {x_col}", fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"scatter_{x_col}_{y_col}.png", dpi=150)
    plt.show()


def pairplot(df: pd.DataFrame, hue_col: str = None) -> None:
    """Pairwise scatter matrix for all numeric columns."""
    num_cols = df.select_dtypes(include='number').columns.tolist()
    plot_df  = df[num_cols + ([hue_col] if hue_col else [])]
    sns.pairplot(plot_df, hue=hue_col, diag_kind='kde', palette='muted')
    plt.suptitle("Pairplot", y=1.02, fontweight='bold')
    plt.savefig("pairplot.png", dpi=150, bbox_inches='tight')
    plt.show()
