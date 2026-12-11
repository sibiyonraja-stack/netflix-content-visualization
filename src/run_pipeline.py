"""End-to-end pipeline runner: Cleaning -> EDA -> ML Prediction Models -> Charts & Screenshots."""

from __future__ import annotations

from src.analysis import run_exploratory_analysis
from src.chart_exporter import export_all_visuals
from src.cleaning import audit_and_clean_netflix_data
from src.models import train_and_evaluate_models


def main() -> None:
    cleaned_df, cleaning_report = audit_and_clean_netflix_data()
    analysis_summary = run_exploratory_analysis(cleaned_df)
    model_bundle = train_and_evaluate_models(cleaned_df)
    exported = export_all_visuals(
        cleaned_df,
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=model_bundle["evaluation"],
    )

    clf = model_bundle["evaluation"]["classification_task"]
    reg = model_bundle["evaluation"]["regression_task"]
    print(f"Cleaned rows: {cleaning_report['cleaned_row_count']}")
    print(f"LogReg Accuracy: {clf['logistic_regression']['accuracy']:.4f}")
    print(f"NaiveBayes Accuracy: {clf['naive_bayes']['accuracy']:.4f}")
    print(f"Ridge Movie Runtime MAE: {reg['ridge_regression']['mae_minutes']} min")
    print(f"Exported {len(exported['charts'])} charts and {len(exported['screenshots'])} screenshots.")


if __name__ == "__main__":
    main()
