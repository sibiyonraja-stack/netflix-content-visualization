# Netflix Content Visualization, Analysis & Prediction Models

An end-to-end **Data Science & Analytics** project exploring Netflix Movies and TV Shows across **Data Cleaning**, **Exploratory Data Analysis (EDA)**, **Graphs & Charts**, **Prediction Models**, and an interactive **Streamlit Dashboard**.

## Deliverable Checklist

- **Data Cleaning**: Deduplication, missing-value imputation (`director`, `cast`, `country`, `rating`), timestamp/duration parsing, and derived attributes (`maturity_tier`, `primary_country`, `primary_genre`) exported to `data/netflix_titles_cleaned.csv` + `outputs/cleaning_report.json`.
- **Analysis**: Statistical profiling (catalog split, peak release years, runtime IQR, release-to-Netflix lag, international share) saved to `outputs/analysis_summary.json`.
- **Visualization**: 8 high-resolution PNG charts in `outputs/charts/` plus interactive Altair charts inside the Streamlit dashboard.
- **Prediction Models**:
  - **Content Type Classification (`Movie` vs. `TV Show`)**: Leak-free Logistic Regression (91.7% test accuracy) and Naive Bayes (91.7% test accuracy), excluding `duration` to avoid target leakage.
  - **Movie Runtime Prediction**: Closed-form Ridge Regression (MAE 19.51 min, RMSE 24.80 min vs. mean baseline RMSE 34.75 min).
- **Dashboard Creation**: Multi-tab Streamlit web app (`app.py`) with sidebar filters, live ML predictor, and downloadable cleaned CSV.
- **Notebook & Output Screenshots**: `notebooks/netflix_analysis_and_modeling.ipynb` and summary screenshots in `outputs/screenshots/`.

## Output Previews

![Dashboard Overview](outputs/screenshots/dashboard_overview.png)
![Data Cleaning and EDA Summary](outputs/screenshots/eda_analysis_summary.png)
![Prediction Models Evaluation](outputs/screenshots/prediction_models_output.png)

## Project Structure

```text
netflix-content-visualization/
├── .streamlit/
│   └── config.toml                          # Netflix-inspired dark theme
├── data/
│   ├── netflix_titles.csv                   # Raw dataset (120 titles)
│   └── netflix_titles_cleaned.csv           # Cleaned & enriched dataset
├── notebooks/
│   └── netflix_analysis_and_modeling.ipynb  # Walkthrough Jupyter notebook
├── outputs/
│   ├── charts/                              # 8 exported PNG visualizations
│   ├── screenshots/                         # Dashboard, EDA, and ML output snapshots
│   ├── analysis_summary.json                # Computed EDA statistics
│   ├── cleaning_report.json                 # Before/after data quality audit
│   └── model_evaluation.json                # Classification & regression metrics
├── src/
│   ├── data_loader.py                       # Loading, tag parsing, filtering, KPIs
│   ├── cleaning.py                          # Explicit data cleaning & audit pipeline
│   ├── analysis.py                          # Statistical EDA & insight extraction
│   ├── models.py                            # Logistic Regression, Naive Bayes & Ridge models
│   ├── chart_exporter.py                    # PNG chart & summary screenshot generator
│   └── run_pipeline.py                      # End-to-end CLI runner
├── tests/
│   └── test_data_loader.py                  # Automated unit tests
├── app.py                                   # Interactive multi-tab Streamlit dashboard
└── requirements.txt
```

## Quick Start

1. Install dependencies (if needed):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the full analytics pipeline (cleaning + EDA + models + charts + screenshots):

   ```bash
   python -m src.run_pipeline
   ```

3. Launch the interactive dashboard:

   ```bash
   streamlit run app.py
   ```

4. Run unit tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

## Using the Full Kaggle Dataset

You can replace `data/netflix_titles.csv` with the full Kaggle *Netflix Movies and TV Shows* CSV (or upload it directly via the sidebar in the Streamlit app) — the schema (`show_id, type, title, director, cast, country, date_added, release_year, rating, duration, listed_in, description`) is identical.
