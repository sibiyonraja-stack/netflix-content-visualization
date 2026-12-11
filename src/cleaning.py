"""Data cleaning pipeline and data quality audit for the Netflix titles dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import DEFAULT_DATA_PATH, load_netflix_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "netflix_titles_cleaned.csv"
CLEANING_REPORT_PATH = PROJECT_ROOT / "outputs" / "cleaning_report.json"


def audit_and_clean_netflix_data(
    raw_csv_path: str | Path = DEFAULT_DATA_PATH,
    output_csv_path: str | Path | None = CLEANED_DATA_PATH,
    report_path: str | Path | None = CLEANING_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run explicit data cleaning steps and return the cleaned DataFrame and audit report."""
    raw_df = pd.read_csv(raw_csv_path)

    missing_before = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    duplicate_rows_before = int(raw_df.duplicated(subset=["show_id"]).sum()) if "show_id" in raw_df.columns else 0
    duplicate_titles_before = int(raw_df.duplicated(subset=["title", "type", "release_year"]).sum())

    # Deduplicate by show_id then title/type/release_year
    deduped_df = raw_df.drop_duplicates(subset=["show_id"]).drop_duplicates(
        subset=["title", "type", "release_year"]
    )
    rows_removed = int(len(raw_df) - len(deduped_df))

    # Load through standardized cleaning pipeline
    cleaned_df = load_netflix_data(raw_csv_path)
    cleaned_df = cleaned_df.drop_duplicates(subset=["show_id"]).drop_duplicates(
        subset=["title", "type", "release_year"]
    ).reset_index(drop=True)

    # Derived analytical columns
    cleaned_df["country_count"] = cleaned_df["countries_list"].apply(
        lambda items: 0 if items == ["Unknown"] else len(items)
    )
    cleaned_df["genre_count"] = cleaned_df["genres_list"].apply(
        lambda items: 0 if items == ["Uncategorized"] else len(items)
    )
    cleaned_df["cast_count"] = cleaned_df["cast"].apply(
        lambda val: 0 if val == "Unknown" else len([x for x in str(val).split(",") if x.strip()])
    )
    cleaned_df["has_director"] = cleaned_df["director"] != "Unknown"
    cleaned_df["is_international"] = cleaned_df["listed_in"].str.contains("International", case=False, na=False)
    cleaned_df["maturity_tier"] = cleaned_df["rating"].apply(_classify_maturity_tier)

    # Serialize clean tabular CSV (excluding Python list columns)
    export_cols = [
        "show_id",
        "type",
        "title",
        "director",
        "cast",
        "country",
        "primary_country",
        "country_count",
        "date_added",
        "year_added",
        "month_added",
        "release_year",
        "rating",
        "maturity_tier",
        "duration",
        "duration_value",
        "duration_unit",
        "listed_in",
        "primary_genre",
        "genre_count",
        "cast_count",
        "has_director",
        "is_international",
        "description",
    ]
    export_df = cleaned_df[[col for col in export_cols if col in cleaned_df.columns]]

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_df.to_csv(out_path, index=False)

    missing_after = {col: int(export_df[col].isna().sum()) for col in export_df.columns}

    report: dict[str, Any] = {
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
        "duplicate_show_ids_found": duplicate_rows_before,
        "duplicate_titles_found": duplicate_titles_before,
        "rows_removed": rows_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "cleaning_steps_applied": [
            "Removed duplicate show_id and (title, type, release_year) records",
            "Imputed missing director, cast, country ('Unknown'), rating ('Unrated'), and listed_in ('Uncategorized')",
            "Parsed date_added into ISO timestamps, year_added, and month_added",
            "Extracted numeric duration_value and duration_unit from duration strings",
            "Normalized multi-valued country and listed_in tags and derived primary_country, primary_genre, country_count, genre_count, cast_count, and maturity_tier",
        ],
    }

    if report_path is not None:
        rep_path = Path(report_path)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report


def _classify_maturity_tier(rating: str) -> str:
    """Group MPAA / TV parental ratings into three clear audience tiers."""
    kids_ratings = {"G", "TV-G", "TV-Y", "TV-Y7", "TV-Y7-FV", "PG", "TV-PG"}
    teen_ratings = {"PG-13", "TV-14"}
    adult_ratings = {"R", "TV-MA", "NC-17"}
    if rating in kids_ratings:
        return "Kids & Family"
    if rating in teen_ratings:
        return "Teens (13+)"
    if rating in adult_ratings:
        return "Mature / Adult"
    return "Unrated / Other"
