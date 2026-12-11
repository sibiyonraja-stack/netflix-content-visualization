"""Unit tests for Netflix content cleaning, EDA, filtering, and prediction models."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import run_exploratory_analysis
from src.cleaning import audit_and_clean_netflix_data
from src.data_loader import (
    DEFAULT_DATA_PATH,
    compute_kpis,
    explode_column_counts,
    filter_netflix_data,
    get_unique_tags,
    load_netflix_data,
)
from src.models import predict_single_title, train_and_evaluate_models


class TestNetflixAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_netflix_data(DEFAULT_DATA_PATH)
        cls.cleaned_df, cls.cleaning_report = audit_and_clean_netflix_data(
            DEFAULT_DATA_PATH, output_csv_path=None, report_path=None
        )
        cls.model_bundle = train_and_evaluate_models(cls.cleaned_df, output_path=None)

    def test_dataset_loads_expected_columns_and_rows(self) -> None:
        self.assertGreaterEqual(len(self.df), 100)
        for col in ("show_id", "type", "title", "release_year", "duration_value", "countries_list", "genres_list"):
            self.assertIn(col, self.df.columns)

    def test_cleaning_audit_fills_missing_metadata(self) -> None:
        self.assertEqual(self.cleaning_report["cleaned_row_count"], len(self.cleaned_df))
        self.assertEqual(self.cleaning_report["missing_values_after"]["director"], 0)
        self.assertEqual(self.cleaning_report["missing_values_after"]["country"], 0)
        self.assertIn("maturity_tier", self.cleaned_df.columns)

    def test_exploratory_analysis_produces_insights(self) -> None:
        summary = run_exploratory_analysis(self.cleaned_df, output_path=None)
        self.assertEqual(summary["total_titles"], len(self.cleaned_df))
        self.assertGreater(len(summary["key_insights"]), 3)
        self.assertGreater(summary["movie_runtime_stats"]["median_min"], 60)

    def test_prediction_models_achieve_reasonable_accuracy(self) -> None:
        eval_data = self.model_bundle["evaluation"]
        logreg_acc = eval_data["classification_task"]["logistic_regression"]["accuracy"]
        nb_acc = eval_data["classification_task"]["naive_bayes"]["accuracy"]
        self.assertGreaterEqual(logreg_acc, 0.75)
        self.assertGreaterEqual(nb_acc, 0.75)

        pred = predict_single_title(
            self.model_bundle,
            release_year=2024,
            has_director=False,
            rating="TV-MA",
            country="South Korea",
            themes=["theme_crime", "theme_drama"],
        )
        self.assertIn(pred["predicted_type"], ("Movie", "TV Show"))
        self.assertGreaterEqual(pred["estimated_movie_runtime_min"], 45.0)

    def test_filter_by_type_country_and_search(self) -> None:
        filtered = filter_netflix_data(
            self.df,
            content_types=["TV Show"],
            countries=["South Korea"],
            search_query="squid",
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered.iloc[0]["title"], "Squid Game")

    def test_explode_column_counts_top_genres(self) -> None:
        top_genres = explode_column_counts(self.df, "genres_list", "genre", top_n=5)
        self.assertEqual(len(top_genres), 5)
        self.assertTrue((top_genres["count"] > 0).all())
        self.assertListEqual(list(top_genres.columns), ["genre", "count"])

    def test_compute_kpis_empty_and_non_empty(self) -> None:
        kpis = compute_kpis(self.df)
        self.assertEqual(kpis["total_titles"], len(self.df))
        self.assertEqual(kpis["movie_count"] + kpis["tv_show_count"], len(self.df))
        self.assertGreater(kpis["unique_countries"], 5)
        self.assertIsNotNone(kpis["median_movie_runtime"])

        empty_kpis = compute_kpis(self.df.iloc[0:0])
        self.assertEqual(empty_kpis["total_titles"], 0)
        self.assertEqual(empty_kpis["top_genre"], "N/A")
        self.assertIsNone(empty_kpis["median_movie_runtime"])

    def test_unique_tags_sorted_and_excludes_unknown(self) -> None:
        countries = get_unique_tags(self.df, "countries_list")
        self.assertNotIn("Unknown", countries)
        self.assertEqual(countries, sorted(countries))


if __name__ == "__main__":
    unittest.main()
