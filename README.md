# 📊 Data Analysis & Visualization Project

A complete, modular data analytics pipeline: clean raw data, generate statistical insights, and produce a rich set of visualizations.

## 🛠 Tech Stack
- **Python 3.10+**
- **Pandas** — Data manipulation & cleaning
- **NumPy** — Numerical operations
- **Matplotlib** — Core plotting
- **Seaborn** — Statistical visualizations

## 📁 Project Structure
```
3_Data_Analytics_Project/
├── main.py            # Full pipeline entry point
├── data_cleaning.py   # Load, audit, clean, standardize
├── visualization.py   # Chart functions (histogram, heatmap, bar, pie…)
├── insights.py        # Stats, correlations, skewness, text report
└── requirements.txt
```

## 🚀 Setup & Run

```bash
cd 3_Data_Analytics_Project
pip install -r requirements.txt
python main.py
```

## 🔄 Pipeline Steps
1. **Load** – uses Titanic dataset by default; swap in any CSV
2. **Audit** – shape, dtypes, nulls, duplicates
3. **Clean** – fill nulls, drop duplicates, normalize column names
4. **Insights** – statistics, top categories, correlations, skewness detection
5. **Visualize** – histogram, KDE, heatmap, bar, line, pie, boxplot, scatter

## 📊 Output Files
| File | Description |
|------|-------------|
| `dist_age.png` | Age distribution histogram |
| `dist_fare.png` | Fare distribution histogram |
| `correlation_heatmap.png` | Pearson correlation heatmap |
| `bar_pclass_fare.png` | Fare by passenger class |
| `pie_sex.png` | Gender distribution |
| `pie_survived.png` | Survival rate |
| `box_pclass_age.png` | Age by class boxplot |
| `scatter_age_fare.png` | Age vs Fare scatter |
| `analysis_report.txt` | Plain-text summary report |

## 💡 Extend This Project
- Replace the Titanic dataset with real-world data (sales, COVID, IPL, etc.)
- Build an interactive Power BI / Tableau dashboard
- Add a Streamlit web dashboard (`streamlit run app.py`)
- Automate report generation to PDF
- Schedule with Apache Airflow for periodic reports
