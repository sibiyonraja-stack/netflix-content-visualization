"""Exploratory Data Analysis (EDA) and statistical insight generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import explode_column_counts, get_unique_tags

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"


def run_exploratory_analysis(
    df: pd.DataFrame,
    output_path: str | Path | None = ANALYSIS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compute descriptive statistics, trends, correlations, and key findings."""
    total_titles = int(len(df))
    type_counts = df["type"].value_counts().to_dict()
    movie_share_pct = round(100.0 * type_counts.get("Movie", 0) / total_titles, 1) if total_titles else 0.0
    show_share_pct = round(100.0 * type_counts.get("TV Show", 0) / total_titles, 1) if total_titles else 0.0

    # Release year & addition year stats
    valid_years = df["release_year"].dropna().astype(int)
    yearly_counts = (
        df.dropna(subset=["release_year"])
        .groupby("release_year")
        .size()
        .sort_index()
    )
    peak_release_year = int(yearly_counts.idxmax()) if not yearly_counts.empty else None
    peak_release_count = int(yearly_counts.max()) if not yearly_counts.empty else 0

    # Addition lag (year_added - release_year)
    lag_df = df.dropna(subset=["year_added", "release_year"]).copy()
    lag_series = (lag_df["year_added"].astype(int) - lag_df["release_year"].astype(int)).clip(lower=0)
    median_release_to_netflix_lag = float(lag_series.median()) if not lag_series.empty else 0.0

    # Movie runtime statistics
    movie_runtimes = df.loc[df["type"] == "Movie", "duration_value"].dropna().astype(float)
    runtime_stats = {
        "count": int(len(movie_runtimes)),
        "mean_min": round(float(movie_runtimes.mean()), 1) if not movie_runtimes.empty else 0.0,
        "median_min": round(float(movie_runtimes.median()), 1) if not movie_runtimes.empty else 0.0,
        "std_min": round(float(movie_runtimes.std(ddof=1)), 1) if len(movie_runtimes) > 1 else 0.0,
        "min_min": int(movie_runtimes.min()) if not movie_runtimes.empty else 0,
        "max_min": int(movie_runtimes.max()) if not movie_runtimes.empty else 0,
        "q25_min": round(float(movie_runtimes.quantile(0.25)), 1) if not movie_runtimes.empty else 0.0,
        "q75_min": round(float(movie_runtimes.quantile(0.75)), 1) if not movie_runtimes.empty else 0.0,
    }

    # TV show season statistics
    show_seasons = df.loc[df["type"] == "TV Show", "duration_value"].dropna().astype(int)
    one_season_share_pct = (
        round(100.0 * float((show_seasons == 1).mean()), 1) if not show_seasons.empty else 0.0
    )

    # Top genres & countries
    top_genres = explode_column_counts(df, "genres_list", "genre", top_n=10).to_dict(orient="records")
    top_countries = explode_column_counts(df, "countries_list", "country", top_n=10).to_dict(orient="records")
    rating_distribution = (
        df["rating"].value_counts().rename_axis("rating").reset_index(name="count").to_dict(orient="records")
    )

    # Correlation between release_year and movie runtime
    movie_year_runtime = df.loc[df["type"] == "Movie", ["release_year", "duration_value"]].dropna()
    if len(movie_year_runtime) > 2:
        corr = float(
            np.corrcoef(
                movie_year_runtime["release_year"].astype(float),
                movie_year_runtime["duration_value"].astype(float),
            )[0, 1]
        )
    else:
        corr = 0.0

    # Key readable insights
    top_genre_name = top_genres[0]["genre"] if top_genres else "N/A"
    top_country_name = top_countries[0]["country"] if top_countries else "N/A"
    mature_count = int(df["rating"].isin(["TV-MA", "R", "NC-17"]).sum())
    mature_share_pct = round(100.0 * mature_count / total_titles, 1) if total_titles else 0.0
    international_share_pct = (
        round(100.0 * float(df["listed_in"].str.contains("International", case=False, na=False).mean()), 1)
        if total_titles
        else 0.0
    )

    insights = [
        f"Catalog split is {movie_share_pct}% Movies ({type_counts.get('Movie', 0)}) and {show_share_pct}% TV Shows ({type_counts.get('TV Show', 0)}).",
        f"Peak release year in the dataset is {peak_release_year} with {peak_release_count} titles.",
        f"Top genre is '{top_genre_name}', and {international_share_pct}% of all titles carry an International tag.",
        f"Top producing country is '{top_country_name}' across {len(get_unique_tags(df, 'countries_list'))} total represented countries.",
        f"Mature-rated content (TV-MA / R / NC-17) accounts for {mature_share_pct}% of the catalog.",
        f"Median movie runtime is {runtime_stats['median_min']} minutes (IQR: {runtime_stats['q25_min']}–{runtime_stats['q75_min']} min), while {one_season_share_pct}% of TV shows have 1 season.",
    ]

    summary: dict[str, Any] = {
        "total_titles": total_titles,
        "type_counts": {str(k): int(v) for k, v in type_counts.items()},
        "movie_share_pct": movie_share_pct,
        "show_share_pct": show_share_pct,
        "release_year_range": {
            "min": int(valid_years.min()) if not valid_years.empty else None,
            "max": int(valid_years.max()) if not valid_years.empty else None,
            "peak_year": peak_release_year,
            "peak_count": peak_release_count,
        },
        "median_release_to_netflix_lag_years": median_release_to_netflix_lag,
        "movie_runtime_stats": runtime_stats,
        "tv_show_single_season_pct": one_season_share_pct,
        "mature_share_pct": mature_share_pct,
        "international_share_pct": international_share_pct,
        "movie_year_runtime_correlation": round(corr, 3),
        "top_genres": top_genres,
        "top_countries": top_countries,
        "rating_distribution": rating_distribution,
        "key_insights": insights,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
