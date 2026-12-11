"""Data loading, cleaning, and aggregation helpers for Netflix content."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "netflix_titles.csv"


def _split_csv_tags(value: object, fallback: str = "Unknown") -> list[str]:
    """Split a comma-separated metadata field into cleaned unique tags."""
    if pd.isna(value):
        return [fallback]
    items = [part.strip() for part in str(value).split(",") if part.strip()]
    return items if items else [fallback]


def load_netflix_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and clean the Netflix titles dataset for visualization."""
    path = Path(csv_path)
    df = pd.read_csv(path)

    for col, fallback in (
        ("director", "Unknown"),
        ("cast", "Unknown"),
        ("country", "Unknown"),
        ("rating", "Unrated"),
        ("listed_in", "Uncategorized"),
        ("description", ""),
    ):
        if col in df.columns:
            df[col] = df[col].fillna(fallback).astype(str).str.strip()
            df.loc[df[col] == "", col] = fallback

    if "date_added" in df.columns:
        parsed_dates = pd.to_datetime(df["date_added"].astype(str).str.strip(), errors="coerce")
        df["date_added_parsed"] = parsed_dates
        df["year_added"] = parsed_dates.dt.year.astype("Int64")
        df["month_added"] = parsed_dates.dt.month_name()
    else:
        df["date_added_parsed"] = pd.NaT
        df["year_added"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        df["month_added"] = pd.Series(pd.NA, index=df.index, dtype="object")

    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").astype("Int64")

    duration_parts = df["duration"].fillna("").astype(str).str.extract(r"(\d+)\s*([A-Za-z]+)")
    df["duration_value"] = pd.to_numeric(duration_parts[0], errors="coerce").astype("Int64")
    df["duration_unit"] = duration_parts[1].fillna("").str.strip()

    df["countries_list"] = df["country"].apply(_split_csv_tags)
    df["genres_list"] = df["listed_in"].apply(lambda val: _split_csv_tags(val, fallback="Uncategorized"))
    df["primary_country"] = df["countries_list"].apply(lambda items: items[0])
    df["primary_genre"] = df["genres_list"].apply(lambda items: items[0])

    return df


def explode_column_counts(
    df: pd.DataFrame,
    list_col: str,
    label_col: str,
    top_n: int = 10,
    exclude_unknown: bool = True,
) -> pd.DataFrame:
    """Count occurrences across a list-valued column and return the top N entries."""
    if df.empty or list_col not in df.columns:
        return pd.DataFrame(columns=[label_col, "count"])

    exploded = df[[list_col]].explode(list_col).rename(columns={list_col: label_col})
    if exclude_unknown:
        exploded = exploded[~exploded[label_col].isin(["Unknown", "Uncategorized"])]

    if exploded.empty:
        return pd.DataFrame(columns=[label_col, "count"])

    counts = (
        exploded[label_col]
        .value_counts()
        .head(top_n)
        .rename_axis(label_col)
        .reset_index(name="count")
    )
    return counts


def get_unique_tags(df: pd.DataFrame, list_col: str, exclude_unknown: bool = True) -> list[str]:
    """Return a sorted list of unique tags from a list-valued column."""
    if df.empty or list_col not in df.columns:
        return []
    tags = {
        tag
        for items in df[list_col]
        for tag in items
        if not exclude_unknown or tag not in {"Unknown", "Uncategorized"}
    }
    return sorted(tags)


def filter_netflix_data(
    df: pd.DataFrame,
    content_types: Iterable[str] | None = None,
    year_range: tuple[int, int] | None = None,
    ratings: Iterable[str] | None = None,
    countries: Iterable[str] | None = None,
    genres: Iterable[str] | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Apply interactive dashboard filters and return the matching subset."""
    filtered = df.copy()

    if content_types:
        selected_types = set(content_types)
        filtered = filtered[filtered["type"].isin(selected_types)]

    if year_range is not None:
        start_year, end_year = year_range
        filtered = filtered[
            filtered["release_year"].notna()
            & (filtered["release_year"] >= start_year)
            & (filtered["release_year"] <= end_year)
        ]

    if ratings:
        selected_ratings = set(ratings)
        filtered = filtered[filtered["rating"].isin(selected_ratings)]

    if countries:
        selected_countries = set(countries)
        filtered = filtered[
            filtered["countries_list"].apply(lambda items: bool(selected_countries.intersection(items)))
        ]

    if genres:
        selected_genres = set(genres)
        filtered = filtered[
            filtered["genres_list"].apply(lambda items: bool(selected_genres.intersection(items)))
        ]

    query = search_query.strip().lower()
    if query:
        search_mask = pd.Series(False, index=filtered.index)
        for col in ("title", "director", "cast", "description"):
            if col in filtered.columns:
                search_mask = search_mask | filtered[col].str.lower().str.contains(query, regex=False, na=False)
        filtered = filtered[search_mask]

    return filtered


def compute_kpis(df: pd.DataFrame) -> dict[str, object]:
    """Compute summary metrics for the currently filtered dataset."""
    total_titles = int(len(df))
    movies_df = df[df["type"] == "Movie"]
    shows_df = df[df["type"] == "TV Show"]

    unique_countries = len(get_unique_tags(df, "countries_list", exclude_unknown=True))

    top_genres = explode_column_counts(df, "genres_list", "genre", top_n=1)
    top_genre = str(top_genres.iloc[0]["genre"]) if not top_genres.empty else "N/A"

    valid_runtimes = movies_df["duration_value"].dropna()
    median_runtime = int(valid_runtimes.median()) if not valid_runtimes.empty else None

    return {
        "total_titles": total_titles,
        "movie_count": int(len(movies_df)),
        "tv_show_count": int(len(shows_df)),
        "unique_countries": unique_countries,
        "top_genre": top_genre,
        "median_movie_runtime": median_runtime,
    }
