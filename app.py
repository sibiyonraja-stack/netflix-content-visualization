"""Interactive Netflix Content Visualization, EDA, and Prediction Dashboard."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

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
from src.models import GENRE_THEME_KEYWORDS, predict_single_title, train_and_evaluate_models

NETFLIX_RED = "#E50914"
TV_ACCENT = "#3B82F6"
EMERALD = "#10B981"
TYPE_COLOR_SCALE = alt.Scale(domain=["Movie", "TV Show"], range=[NETFLIX_RED, TV_ACCENT])

st.set_page_config(
    page_title="Netflix Content Visualization & Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_dataset(uploaded_file) -> tuple[pd.DataFrame, dict]:
    """Load and clean either a user-uploaded CSV or the bundled sample dataset."""
    if uploaded_file is not None:
        raw_df = load_netflix_data(uploaded_file)
        report = {
            "raw_row_count": int(len(raw_df)),
            "cleaned_row_count": int(len(raw_df)),
            "rows_removed": 0,
            "missing_values_before": {},
            "missing_values_after": {col: int(raw_df[col].isna().sum()) for col in raw_df.columns},
            "cleaning_steps_applied": ["Standardized uploaded CSV fields via load_netflix_data"],
        }
        return raw_df, report

    return audit_and_clean_netflix_data(DEFAULT_DATA_PATH, output_csv_path=None, report_path=None)


@st.cache_resource
def get_trained_models(df_hash_key: int, _df: pd.DataFrame) -> dict:
    """Train and cache classification and regression models for the active dataset."""
    return train_and_evaluate_models(_df, output_path=None)


def build_type_donut_chart(df: pd.DataFrame) -> alt.Chart:
    counts = df["type"].value_counts().rename_axis("type").reset_index(name="count")
    return (
        alt.Chart(counts)
        .mark_arc(innerRadius=55, outerRadius=95)
        .encode(
            theta=alt.Theta("count:Q"),
            color=alt.Color("type:N", scale=TYPE_COLOR_SCALE, legend=alt.Legend(title="Content Type")),
            tooltip=[alt.Tooltip("type:N", title="Type"), alt.Tooltip("count:Q", title="Titles", format=",")],
        )
        .properties(height=280)
    )


def build_yearly_trend_chart(df: pd.DataFrame) -> alt.Chart:
    yearly = (
        df.dropna(subset=["release_year"])
        .groupby(["release_year", "type"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return (
        alt.Chart(yearly)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("release_year:O", title="Release Year"),
            y=alt.Y("count:Q", title="Number of Titles"),
            color=alt.Color("type:N", scale=TYPE_COLOR_SCALE, legend=alt.Legend(title="Type")),
            tooltip=[
                alt.Tooltip("release_year:O", title="Release Year"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("count:Q", title="Titles", format=","),
            ],
        )
        .properties(height=280)
    )


def build_ranked_bar_chart(counts_df: pd.DataFrame, label_col: str, title: str, bar_color: str) -> alt.Chart:
    return (
        alt.Chart(counts_df)
        .mark_bar(color=bar_color, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("count:Q", title="Titles"),
            y=alt.Y(f"{label_col}:N", sort="-x", title=None),
            tooltip=[alt.Tooltip(f"{label_col}:N", title=title), alt.Tooltip("count:Q", title="Titles", format=",")],
        )
        .properties(height=320)
    )


def build_rating_chart(df: pd.DataFrame) -> alt.Chart:
    rating_counts = df.groupby(["rating", "type"], as_index=False).size().rename(columns={"size": "count"})
    return (
        alt.Chart(rating_counts)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("rating:N", sort="-y", title="Rating"),
            y=alt.Y("count:Q", title="Titles"),
            color=alt.Color("type:N", scale=TYPE_COLOR_SCALE, legend=alt.Legend(title="Type")),
            xOffset="type:N",
            tooltip=[
                alt.Tooltip("rating:N", title="Rating"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("count:Q", title="Titles", format=","),
            ],
        )
        .properties(height=300)
    )


def build_duration_charts(df: pd.DataFrame) -> tuple[alt.Chart | None, alt.Chart | None]:
    movies = df[(df["type"] == "Movie") & df["duration_value"].notna()]
    shows = df[(df["type"] == "TV Show") & df["duration_value"].notna()]

    movie_chart = None
    if not movies.empty:
        movie_chart = (
            alt.Chart(movies)
            .mark_bar(color=NETFLIX_RED, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("duration_value:Q", bin=alt.Bin(maxbins=16), title="Runtime (minutes)"),
                y=alt.Y("count():Q", title="Movies"),
                tooltip=[alt.Tooltip("count():Q", title="Movies")],
            )
            .properties(height=280)
        )

    show_chart = None
    if not shows.empty:
        season_counts = (
            shows.groupby("duration_value", as_index=False)
            .size()
            .rename(columns={"duration_value": "seasons", "size": "count"})
        )
        show_chart = (
            alt.Chart(season_counts)
            .mark_bar(color=TV_ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("seasons:O", title="Number of Seasons"),
                y=alt.Y("count:Q", title="TV Shows"),
                tooltip=[alt.Tooltip("seasons:O", title="Seasons"), alt.Tooltip("count:Q", title="TV Shows", format=",")],
            )
            .properties(height=280)
        )

    return movie_chart, show_chart


def render_overview_tab(filtered_df: pd.DataFrame) -> None:
    """Render primary visualization charts for the filtered catalog."""
    row1_left, row1_right = st.columns([1, 2])
    with row1_left:
        st.subheader("Movies vs. TV Shows")
        st.altair_chart(build_type_donut_chart(filtered_df), width="stretch")
    with row1_right:
        st.subheader("Titles by Release Year")
        st.altair_chart(build_yearly_trend_chart(filtered_df), width="stretch")

    row2_left, row2_right = st.columns(2)
    with row2_left:
        st.subheader("Top 10 Genres")
        top_genres = explode_column_counts(filtered_df, "genres_list", "genre", top_n=10)
        st.altair_chart(build_ranked_bar_chart(top_genres, "genre", "Genre", NETFLIX_RED), width="stretch")
    with row2_right:
        st.subheader("Top 10 Producing Countries")
        top_countries = explode_column_counts(filtered_df, "countries_list", "country", top_n=10)
        st.altair_chart(build_ranked_bar_chart(top_countries, "country", "Country", TV_ACCENT), width="stretch")

    st.subheader("Content Ratings Breakdown")
    st.altair_chart(build_rating_chart(filtered_df), width="stretch")

    movie_dur_chart, show_dur_chart = build_duration_charts(filtered_df)
    dur_left, dur_right = st.columns(2)
    with dur_left:
        st.subheader("Movie Runtime Distribution")
        if movie_dur_chart is not None:
            st.altair_chart(movie_dur_chart, width="stretch")
        else:
            st.info("No movies in the current selection.")
    with dur_right:
        st.subheader("TV Show Seasons Breakdown")
        if show_dur_chart is not None:
            st.altair_chart(show_dur_chart, width="stretch")
        else:
            st.info("No TV shows in the current selection.")


def render_cleaning_and_eda_tab(filtered_df: pd.DataFrame, cleaning_report: dict) -> None:
    """Render data cleaning audit metrics and exploratory analysis insights."""
    analysis_summary = run_exploratory_analysis(filtered_df, output_path=None)

    st.subheader("Key Analytical Findings")
    for insight in analysis_summary["key_insights"]:
        st.markdown(f"- {insight}")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Data Cleaning Audit")
        st.write(
            f"Raw records: **{cleaning_report['raw_row_count']:,}** | "
            f"Cleaned records: **{cleaning_report['cleaned_row_count']:,}** | "
            f"Duplicates removed: **{cleaning_report['rows_removed']}**"
        )
        for step in cleaning_report["cleaning_steps_applied"]:
            st.markdown(f"✓ {step}")

        if cleaning_report["missing_values_before"]:
            audit_rows = [
                {
                    "Column": col,
                    "Missing Before": before_cnt,
                    "Missing After": cleaning_report["missing_values_after"].get(col, 0),
                }
                for col, before_cnt in cleaning_report["missing_values_before"].items()
                if before_cnt > 0 or cleaning_report["missing_values_after"].get(col, 0) > 0
            ]
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    with right:
        st.subheader("Statistical Summary (Filtered Selection)")
        rt = analysis_summary["movie_runtime_stats"]
        stats_df = pd.DataFrame(
            [
                {"Metric": "Movie Share", "Value": f"{analysis_summary['movie_share_pct']}%"},
                {"Metric": "TV Show Share", "Value": f"{analysis_summary['show_share_pct']}%"},
                {"Metric": "International Share", "Value": f"{analysis_summary['international_share_pct']}%"},
                {"Metric": "Mature Content Share (TV-MA / R)", "Value": f"{analysis_summary['mature_share_pct']}%"},
                {"Metric": "Median Release-to-Netflix Lag", "Value": f"{analysis_summary['median_release_to_netflix_lag_years']} yrs"},
                {"Metric": "Movie Runtime Mean ± Std", "Value": f"{rt['mean_min']} ± {rt['std_min']} min"},
                {"Metric": "Movie Runtime IQR (Q25–Q75)", "Value": f"{rt['q25_min']} – {rt['q75_min']} min"},
                {"Metric": "Single-Season TV Show Share", "Value": f"{analysis_summary['tv_show_single_season_pct']}%"},
            ]
        )
        st.dataframe(stats_df, width="stretch", hide_index=True)


def render_prediction_models_tab(raw_df: pd.DataFrame) -> None:
    """Render ML model evaluation metrics, feature importance, and interactive predictor."""
    if len(raw_df) < 20 or raw_df["type"].nunique() < 2:
        st.info("Upload a dataset with at least 20 rows containing both Movies and TV Shows to train models.")
        return

    model_bundle = get_trained_models(len(raw_df), raw_df)
    eval_data = model_bundle["evaluation"]
    clf = eval_data["classification_task"]
    logreg = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_data["regression_task"]

    st.subheader("1. Content Type Classification (`Movie` vs. `TV Show`)")
    st.caption(
        "Trained on release year, director presence, cast/country/genre counts, ratings, countries, and normalized genre themes (`duration` excluded to prevent data leakage)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LogReg Accuracy", f"{logreg['accuracy'] * 100:.1f}%")
    m2.metric("LogReg F1 Score", f"{logreg['f1_score'] * 100:.1f}%")
    m3.metric("Naive Bayes Accuracy", f"{nb['accuracy'] * 100:.1f}%")
    m4.metric("Train / Test Split", f"{clf['train_samples']} / {clf['test_samples']}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Top Predictive Features (Logistic Regression Weights)**")
        weights_df = pd.DataFrame(clf["top_feature_weights"][:10])
        weights_df["Direction"] = weights_df["weight"].apply(lambda w: "TV Show (+)" if w >= 0 else "Movie (-)")
        fi_chart = (
            alt.Chart(weights_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("weight:Q", title="Standardized Weight"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(domain=["Movie (-)", "TV Show (+)"], range=[NETFLIX_RED, TV_ACCENT]),
                ),
                tooltip=["feature:N", "weight:Q", "Direction:N"],
            )
            .properties(height=320)
        )
        st.altair_chart(fi_chart, width="stretch")

    with right:
        st.markdown("**Confusion Matrix (Logistic Regression Test Set)**")
        cm = logreg["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Movie", "Predicted": "Movie", "Count": cm["tn"]},
                {"Actual": "Movie", "Predicted": "TV Show", "Count": cm["fp"]},
                {"Actual": "TV Show", "Predicted": "Movie", "Count": cm["fn"]},
                {"Actual": "TV Show", "Predicted": "TV Show", "Count": cm["tp"]},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted Type"),
                y=alt.Y("Actual:N", title="Actual Type"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="reds")),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=320)
        )
        text = cm_chart.mark_text(baseline="middle", fontSize=22, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.value("#FFFFFF"),
        )
        st.altair_chart(cm_chart + text, width="stretch")

    st.divider()
    st.subheader("2. Movie Runtime Prediction (`Ridge Regression`)")
    r1, r2, r3 = st.columns(3)
    r1.metric("Ridge Test MAE", f"{reg['ridge_regression']['mae_minutes']} min")
    r2.metric("Mean Baseline MAE", f"{reg['mean_baseline']['mae_minutes']} min")
    r3.metric("Ridge R² Score", f"{reg['ridge_regression']['r2_score']}")

    st.dataframe(pd.DataFrame(reg["sample_predictions"]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("3. Interactive Live Predictor")
    with st.form("live_predictor_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_year = st.number_input("Release Year", min_value=1980, max_value=2030, value=2024)
            in_has_dir = st.checkbox("Has Listed Director", value=False)
        with c2:
            in_rating = st.selectbox("Rating", options=model_bundle["feature_metadata"]["top_ratings"])
            in_country = st.selectbox("Primary Country", options=model_bundle["feature_metadata"]["top_countries"])
        with c3:
            in_cast = st.slider("Cast Size", min_value=0, max_value=10, value=3)
            in_themes = st.multiselect(
                "Genre Themes",
                options=list(GENRE_THEME_KEYWORDS.keys()),
                default=["theme_drama", "theme_crime"],
            )
        submitted = st.form_submit_button("Predict Content Type & Runtime")

    if submitted:
        pred = predict_single_title(
            model_bundle,
            release_year=int(in_year),
            has_director=in_has_dir,
            rating=in_rating,
            country=in_country,
            themes=in_themes,
            cast_count=in_cast,
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Type", pred["predicted_type"])
        p2.metric("TV Show Probability", f"{pred['probability_tv_show'] * 100:.1f}%")
        p3.metric("Estimated Movie Runtime", f"{pred['estimated_movie_runtime_min']} min")


def render_explorer_tab(filtered_df: pd.DataFrame) -> None:
    """Render searchable catalog table and cleaned CSV download button."""
    st.subheader("Explore Matching Titles")
    display_cols = [
        "title",
        "type",
        "release_year",
        "rating",
        "duration",
        "primary_country",
        "listed_in",
        "director",
    ]
    st.dataframe(
        filtered_df[display_cols].sort_values(by=["release_year", "title"], ascending=[False, True]),
        width="stretch",
        hide_index=True,
    )
    csv_bytes = filtered_df.drop(columns=["countries_list", "genres_list"], errors="ignore").to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Cleaned CSV",
        data=csv_bytes,
        file_name="netflix_titles_filtered_cleaned.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("🎬 Netflix Content Visualization & Analytics")
    st.caption(
        "End-to-end Data Cleaning, Exploratory Analysis, Visualization, and Prediction Models for Netflix Movies & TV Shows."
    )

    with st.sidebar:
        st.header("Dataset & Filters")
        uploaded_file = st.file_uploader(
            "Upload Netflix CSV (optional)",
            type=["csv"],
            help="Supports the standard Kaggle netflix_titles.csv schema.",
        )

        raw_df, cleaning_report = get_dataset(uploaded_file)

        search_query = st.text_input("Search title, cast, or director", placeholder="e.g. Stranger Things, Scorsese")

        available_types = sorted(raw_df["type"].dropna().unique().tolist())
        selected_types = st.multiselect("Content Type", options=available_types, default=available_types)

        valid_years = raw_df["release_year"].dropna()
        min_year = int(valid_years.min()) if not valid_years.empty else 1990
        max_year = int(valid_years.max()) if not valid_years.empty else 2024
        year_range = st.slider(
            "Release Year Range",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
        )

        available_ratings = sorted(raw_df["rating"].dropna().unique().tolist())
        selected_ratings = st.multiselect("Rating", options=available_ratings)

        available_countries = get_unique_tags(raw_df, "countries_list")
        selected_countries = st.multiselect("Country", options=available_countries)

        available_genres = get_unique_tags(raw_df, "genres_list")
        selected_genres = st.multiselect("Genre", options=available_genres)

    filtered_df = filter_netflix_data(
        raw_df,
        content_types=selected_types,
        year_range=year_range,
        ratings=selected_ratings,
        countries=selected_countries,
        genres=selected_genres,
        search_query=search_query,
    )

    kpis = compute_kpis(filtered_df)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Titles", f"{kpis['total_titles']:,}")
    col2.metric("Movies", f"{kpis['movie_count']:,}")
    col3.metric("TV Shows", f"{kpis['tv_show_count']:,}")
    col4.metric("Countries", f"{kpis['unique_countries']:,}")
    median_runtime = kpis["median_movie_runtime"]
    col5.metric("Median Movie Runtime", f"{median_runtime} min" if median_runtime is not None else "N/A")

    if filtered_df.empty:
        st.warning("No titles match your current filters. Try widening the year range or clearing some filter tags.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Overview & Visualizations", "🧹 Data Cleaning & EDA", "🤖 Prediction Models", "🔍 Catalog Explorer"]
    )
    with tab1:
        render_overview_tab(filtered_df)
    with tab2:
        render_cleaning_and_eda_tab(filtered_df, cleaning_report)
    with tab3:
        render_prediction_models_tab(raw_df)
    with tab4:
        render_explorer_tab(filtered_df)


if __name__ == "__main__":
    main()
