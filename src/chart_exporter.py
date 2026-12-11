"""Generate high-resolution PNG charts and summary output screenshots using Pillow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.data_loader import explode_column_counts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"

BG_COLOR = "#141414"
CARD_COLOR = "#1E1E1E"
GRID_COLOR = "#2D2D2D"
TEXT_PRIMARY = "#F5F5F1"
TEXT_MUTED = "#A3A3A3"
NETFLIX_RED = "#E50914"
TV_BLUE = "#3B82F6"
GREEN_ACCENT = "#10B981"
AMBER_ACCENT = "#F59E0B"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean Windows sans-serif font with fallback to Pillow's default."""
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
    )
    for font_name in candidates:
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _new_canvas(width: int = 1200, height: int = 680) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), BG_COLOR)
    draw = ImageDraw.Draw(img)
    return img, draw


def _draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, width: int = 1200) -> None:
    title_font = _load_font(30, bold=True)
    sub_font = _load_font(17, bold=False)
    draw.rectangle([0, 0, width, 6], fill=NETFLIX_RED)
    draw.text((48, 28), title, fill=TEXT_PRIMARY, font=title_font)
    draw.text((48, 68), subtitle, fill=TEXT_MUTED, font=sub_font)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _truncate(text: str, max_len: int = 28) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def export_content_type_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    _draw_header(draw, "Content Type Mix: Movies vs. TV Shows", "Share of total titles in the cleaned catalog", 1000)

    counts = df["type"].value_counts()
    movies = int(counts.get("Movie", 0))
    shows = int(counts.get("TV Show", 0))
    total = max(1, movies + shows)

    cx, cy, r_outer, r_inner = 310, 355, 175, 95
    movie_angle = 360.0 * movies / total
    bbox = [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer]
    draw.pieslice(bbox, start=-90, end=-90 + movie_angle, fill=NETFLIX_RED, outline=BG_COLOR, width=3)
    draw.pieslice(bbox, start=-90 + movie_angle, end=270, fill=TV_BLUE, outline=BG_COLOR, width=3)
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=BG_COLOR)

    big_font = _load_font(36, bold=True)
    lbl_font = _load_font(18, bold=False)
    total_str = f"{total:,}"
    tw = _text_width(draw, total_str, big_font)
    draw.text((cx - tw // 2, cy - 26), total_str, fill=TEXT_PRIMARY, font=big_font)
    sub_str = "Total Titles"
    sw = _text_width(draw, sub_str, lbl_font)
    draw.text((cx - sw // 2, cy + 16), sub_str, fill=TEXT_MUTED, font=lbl_font)

    # Legend cards on the right
    card_font = _load_font(22, bold=True)
    small_font = _load_font(17)
    for idx, (label, count, color) in enumerate(
        [("Movies", movies, NETFLIX_RED), ("TV Shows", shows, TV_BLUE)]
    ):
        y0 = 230 + idx * 145
        draw.rounded_rectangle([560, y0, 920, y0 + 115], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([560, y0, 572, y0 + 115], fill=color)
        pct = 100.0 * count / total
        draw.text((595, y0 + 22), label, fill=TEXT_PRIMARY, font=card_font)
        draw.text((595, y0 + 60), f"{count:,} titles  ({pct:.1f}%)", fill=TEXT_MUTED, font=small_font)

    img.save(out_path)


def export_yearly_trend_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Catalog Growth by Release Year", "Stacked annual title count split by Movies and TV Shows")

    yearly = (
        df.dropna(subset=["release_year"])
        .assign(release_year=lambda d: d["release_year"].astype(int))
        .groupby(["release_year", "type"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    if len(yearly) > 15:
        yearly = yearly.tail(15)

    years = yearly.index.tolist()
    movies = [int(yearly.loc[y, "Movie"]) if "Movie" in yearly.columns else 0 for y in years]
    shows = [int(yearly.loc[y, "TV Show"]) if "TV Show" in yearly.columns else 0 for y in years]
    max_total = max([m + s for m, s in zip(movies, shows)] or [1])

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(14)
    val_font = _load_font(13, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = int(round(max_total * step / 4))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(gval)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    n = max(1, len(years))
    slot_w = (x1 - x0) / n
    bar_w = max(14, int(slot_w * 0.62))

    for i, (yr, m_cnt, s_cnt) in enumerate(zip(years, movies, shows)):
        bx = int(x0 + i * slot_w + (slot_w - bar_w) / 2)
        m_h = int((m_cnt / max_total) * (y1 - y0))
        s_h = int((s_cnt / max_total) * (y1 - y0))
        if m_h > 0:
            draw.rectangle([bx, y1 - m_h, bx + bar_w, y1], fill=NETFLIX_RED)
        if s_h > 0:
            draw.rectangle([bx, y1 - m_h - s_h, bx + bar_w, y1 - m_h], fill=TV_BLUE)

        total_lbl = str(m_cnt + s_cnt)
        tw = _text_width(draw, total_lbl, val_font)
        draw.text((bx + (bar_w - tw) // 2, y1 - m_h - s_h - 18), total_lbl, fill=TEXT_PRIMARY, font=val_font)

        yr_lbl = str(yr)
        yw = _text_width(draw, yr_lbl, axis_font)
        draw.text((bx + (bar_w - yw) // 2, y1 + 12), yr_lbl, fill=TEXT_MUTED, font=axis_font)

    # Legend
    leg_font = _load_font(16, bold=True)
    draw.rectangle([900, 108, 918, 126], fill=NETFLIX_RED)
    draw.text((926, 106), "Movie", fill=TEXT_PRIMARY, font=leg_font)
    draw.rectangle([1010, 108, 1028, 126], fill=TV_BLUE)
    draw.text((1036, 106), "TV Show", fill=TEXT_PRIMARY, font=leg_font)

    img.save(out_path)


def export_horizontal_bar_chart(
    counts_df: pd.DataFrame,
    label_col: str,
    title: str,
    subtitle: str,
    bar_color: str,
    out_path: Path,
) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, title, subtitle)

    rows = counts_df.head(10).iloc[::-1]  # reverse so top item renders at top
    if rows.empty:
        img.save(out_path)
        return

    max_val = max(1, int(rows["count"].max()))
    x0, y0, x1, y1 = 310, 135, 1110, 600
    lbl_font = _load_font(17)
    val_font = _load_font(16, bold=True)

    for step in range(5):
        gx = int(x0 + (x1 - x0) * step / 4)
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        tick = str(int(round(max_val * step / 4)))
        draw.text((gx - _text_width(draw, tick, lbl_font) // 2, y1 + 12), tick, fill=TEXT_MUTED, font=lbl_font)

    n = len(rows)
    row_h = (y1 - y0) / n
    bar_h = max(18, int(row_h * 0.6))

    for idx, (_, row) in enumerate(rows.iterrows()):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        name = _truncate(str(row[label_col]), 28)
        cnt = int(row["count"])
        bw = int((cnt / max_val) * (x1 - x0))
        draw.rounded_rectangle([x0, cy, max(x0 + 4, x0 + bw), cy + bar_h], radius=5, fill=bar_color)

        nw = _text_width(draw, name, lbl_font)
        draw.text((x0 - nw - 16, cy + (bar_h - 18) // 2), name, fill=TEXT_PRIMARY, font=lbl_font)
        draw.text((x0 + bw + 12, cy + (bar_h - 18) // 2), f"{cnt:,}", fill=TEXT_PRIMARY, font=val_font)

    img.save(out_path)


def export_ratings_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Content Ratings Distribution", "Comparison across Movies and TV Shows")

    grouped = df.groupby(["rating", "type"]).size().unstack(fill_value=0)
    grouped["total"] = grouped.sum(axis=1)
    grouped = grouped.sort_values("total", ascending=False).head(8)

    ratings = grouped.index.tolist()
    movies = [int(grouped.loc[r, "Movie"]) if "Movie" in grouped.columns else 0 for r in ratings]
    shows = [int(grouped.loc[r, "TV Show"]) if "TV Show" in grouped.columns else 0 for r in ratings]
    max_val = max(movies + shows + [1])

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(15)
    val_font = _load_font(14, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = int(round(max_val * step / 4))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(gval)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    n = max(1, len(ratings))
    slot_w = (x1 - x0) / n
    sub_w = max(14, int(slot_w * 0.28))

    for i, (rat, m_cnt, s_cnt) in enumerate(zip(ratings, movies, shows)):
        center_x = x0 + i * slot_w + slot_w / 2
        mx0 = int(center_x - sub_w - 3)
        sx0 = int(center_x + 3)

        mh = int((m_cnt / max_val) * (y1 - y0))
        sh = int((s_cnt / max_val) * (y1 - y0))
        if mh > 0:
            draw.rectangle([mx0, y1 - mh, mx0 + sub_w, y1], fill=NETFLIX_RED)
            draw.text((mx0 + 2, y1 - mh - 18), str(m_cnt), fill=TEXT_PRIMARY, font=val_font)
        if sh > 0:
            draw.rectangle([sx0, y1 - sh, sx0 + sub_w, y1], fill=TV_BLUE)
            draw.text((sx0 + 2, y1 - sh - 18), str(s_cnt), fill=TEXT_PRIMARY, font=val_font)

        rw = _text_width(draw, rat, axis_font)
        draw.text((int(center_x - rw // 2), y1 + 14), rat, fill=TEXT_PRIMARY, font=axis_font)

    leg_font = _load_font(16, bold=True)
    draw.rectangle([900, 108, 918, 126], fill=NETFLIX_RED)
    draw.text((926, 106), "Movie", fill=TEXT_PRIMARY, font=leg_font)
    draw.rectangle([1010, 108, 1028, 126], fill=TV_BLUE)
    draw.text((1036, 106), "TV Show", fill=TEXT_PRIMARY, font=leg_font)

    img.save(out_path)


def export_runtime_histogram(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Movie Runtime Distribution", "Histogram of film durations (in minutes) with median marker")

    runtimes = df.loc[df["type"] == "Movie", "duration_value"].dropna().astype(float).to_numpy()
    if len(runtimes) == 0:
        img.save(out_path)
        return

    counts, bin_edges = np.histogram(runtimes, bins=10)
    max_cnt = max(1, int(counts.max()))
    median_val = float(np.median(runtimes))

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(14)
    val_font = _load_font(14, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = int(round(max_cnt * step / 4))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(gval)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    n_bins = len(counts)
    slot_w = (x1 - x0) / n_bins
    for i, cnt in enumerate(counts):
        bx0 = int(x0 + i * slot_w + 4)
        bx1 = int(x0 + (i + 1) * slot_w - 4)
        bh = int((cnt / max_cnt) * (y1 - y0))
        if bh > 0:
            draw.rectangle([bx0, y1 - bh, bx1, y1], fill=NETFLIX_RED)
            lbl = str(int(cnt))
            draw.text(((bx0 + bx1 - _text_width(draw, lbl, val_font)) // 2, y1 - bh - 20), lbl, fill=TEXT_PRIMARY, font=val_font)

        bin_lbl = f"{int(bin_edges[i])}-{int(bin_edges[i + 1])}"
        bw = _text_width(draw, bin_lbl, axis_font)
        draw.text(((bx0 + bx1 - bw) // 2, y1 + 14), bin_lbl, fill=TEXT_MUTED, font=axis_font)

    # Median dashed marker
    min_r, max_r = float(bin_edges[0]), float(bin_edges[-1])
    if max_r > min_r:
        mx = int(x0 + ((median_val - min_r) / (max_r - min_r)) * (x1 - x0))
        for dy in range(y0, y1, 14):
            draw.line([(mx, dy), (mx, min(dy + 8, y1))], fill=AMBER_ACCENT, width=3)
        med_lbl = f"Median: {median_val:.0f} min"
        draw.text((min(mx + 10, x1 - 180), y0 + 8), med_lbl, fill=AMBER_ACCENT, font=_load_font(17, bold=True))

    img.save(out_path)


def export_confusion_matrix_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    clf = eval_summary["classification_task"]
    logreg = clf["logistic_regression"]
    cm = logreg["confusion_matrix"]
    _draw_header(
        draw,
        "Content Type Classifier — Confusion Matrix",
        f"Logistic Regression Test Evaluation (n={clf['test_samples']}, Accuracy={logreg['accuracy']*100:.1f}%)",
        1000,
    )

    cells = [
        ("True Movie (TN)", cm["tn"], GREEN_ACCENT, 260, 210),
        ("False TV Show (FP)", cm["fp"], "#EF4444", 490, 210),
        ("False Movie (FN)", cm["fn"], "#EF4444", 260, 390),
        ("True TV Show (TP)", cm["tp"], GREEN_ACCENT, 490, 390),
    ]
    num_font = _load_font(42, bold=True)
    sub_font = _load_font(15, bold=True)
    hdr_font = _load_font(18, bold=True)

    draw.text((310, 165), "Predicted: Movie", fill=TEXT_MUTED, font=hdr_font)
    draw.text((520, 165), "Predicted: TV Show", fill=TEXT_MUTED, font=hdr_font)
    draw.text((90, 285), "Actual: Movie", fill=TEXT_MUTED, font=hdr_font)
    draw.text((70, 465), "Actual: TV Show", fill=TEXT_MUTED, font=hdr_font)

    for label, value, color, cx0, cy0 in cells:
        draw.rounded_rectangle([cx0, cy0, cx0 + 210, cy0 + 155], radius=12, fill=CARD_COLOR, outline=color, width=3)
        val_str = str(value)
        vw = _text_width(draw, val_str, num_font)
        draw.text((cx0 + (210 - vw) // 2, cy0 + 38), val_str, fill=color, font=num_font)
        lw = _text_width(draw, label, sub_font)
        draw.text((cx0 + (210 - lw) // 2, cy0 + 106), label, fill=TEXT_PRIMARY, font=sub_font)

    # Metrics box on right
    draw.rounded_rectangle([740, 210, 945, 545], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((765, 235), "Test Metrics", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    metrics_lines = [
        ("Accuracy", f"{logreg['accuracy']*100:.1f}%"),
        ("Precision", f"{logreg['precision']*100:.1f}%"),
        ("Recall", f"{logreg['recall']*100:.1f}%"),
        ("F1 Score", f"{logreg['f1_score']*100:.1f}%"),
    ]
    for i, (m_name, m_val) in enumerate(metrics_lines):
        yy = 290 + i * 60
        draw.text((765, yy), m_name, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((765, yy + 22), m_val, fill=TEXT_PRIMARY, font=_load_font(20, bold=True))

    img.save(out_path)


def export_feature_importance_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(
        draw,
        "Top Predictive Features (Logistic Regression)",
        "Positive weights push toward TV Show; negative weights push toward Movie",
    )

    weights = eval_summary["classification_task"]["top_feature_weights"][:10][::-1]
    if not weights:
        img.save(out_path)
        return

    max_abs = max(0.1, max(abs(w["weight"]) for w in weights))
    mid_x = 690
    span = 370
    y0, y1 = 140, 610
    lbl_font = _load_font(16)
    val_font = _load_font(15, bold=True)

    draw.line([(mid_x, y0), (mid_x, y1)], fill=TEXT_MUTED, width=2)
    row_h = (y1 - y0) / len(weights)
    bar_h = max(18, int(row_h * 0.58))

    for idx, item in enumerate(weights):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        wt = float(item["weight"])
        bw = int((abs(wt) / max_abs) * span)
        color = TV_BLUE if wt >= 0 else NETFLIX_RED
        if wt >= 0:
            draw.rounded_rectangle([mid_x, cy, mid_x + max(4, bw), cy + bar_h], radius=4, fill=color)
            draw.text((mid_x + bw + 10, cy + 4), f"+{wt:.2f}", fill=TEXT_PRIMARY, font=val_font)
        else:
            draw.rounded_rectangle([mid_x - max(4, bw), cy, mid_x, cy + bar_h], radius=4, fill=color)
            val_str = f"{wt:.2f}"
            draw.text((mid_x - bw - _text_width(draw, val_str, val_font) - 10, cy + 4), val_str, fill=TEXT_PRIMARY, font=val_font)

        feat_name = _truncate(item["feature"], 28)
        draw.text((48, cy + 4), feat_name, fill=TEXT_PRIMARY, font=lbl_font)

    draw.text((mid_x - 165, 108), "← Predicts Movie", fill=NETFLIX_RED, font=_load_font(16, bold=True))
    draw.text((mid_x + 15, 108), "Predicts TV Show →", fill=TV_BLUE, font=_load_font(16, bold=True))

    img.save(out_path)


def export_output_screenshots(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> list[Path]:
    """Create crisp visual output snapshots summarizing the Dashboard, EDA, and ML Models."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Dashboard overview composite
    dash_path = screenshots_dir / "dashboard_overview.png"
    img, draw = _new_canvas(1400, 860)
    _draw_header(draw, "Netflix Content Visualization — Dashboard Overview", "Streamlit + Altair Interactive Analytics Summary", 1400)

    kpis = [
        ("Total Titles", f"{analysis_summary['total_titles']:,}", NETFLIX_RED),
        ("Movies", f"{analysis_summary['type_counts'].get('Movie', 0):,}", NETFLIX_RED),
        ("TV Shows", f"{analysis_summary['type_counts'].get('TV Show', 0):,}", TV_BLUE),
        ("Median Runtime", f"{analysis_summary['movie_runtime_stats']['median_min']:.0f} min", AMBER_ACCENT),
        ("International", f"{analysis_summary['international_share_pct']}%", GREEN_ACCENT),
    ]
    for i, (lbl, val, accent) in enumerate(kpis):
        x0 = 48 + i * 265
        draw.rounded_rectangle([x0, 120, x0 + 245, 225], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([x0, 120, x0 + 245, 126], fill=accent)
        draw.text((x0 + 18, 142), lbl, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((x0 + 18, 174), val, fill=TEXT_PRIMARY, font=_load_font(30, bold=True))

    # Embed miniature previews of generated charts
    chart_mix = Image.open(CHARTS_DIR / "01_content_type_mix.png").resize((630, 390))
    chart_trend = Image.open(CHARTS_DIR / "02_yearly_release_trend.png").resize((660, 390))
    img.paste(chart_mix, (48, 255))
    img.paste(chart_trend, (692, 255))

    draw.rounded_rectangle([48, 668, 1352, 825], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((70, 686), "Key Analytical Findings", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for idx, insight in enumerate(analysis_summary["key_insights"][:4]):
        draw.text((70, 722 + idx * 24), f"•  {insight}", fill=TEXT_MUTED, font=_load_font(15))
    img.save(dash_path)
    saved.append(dash_path)

    # 2. Data Cleaning & EDA summary screenshot
    eda_path = screenshots_dir / "eda_analysis_summary.png"
    img2, draw2 = _new_canvas(1300, 780)
    _draw_header(draw2, "Data Cleaning Audit & Exploratory Data Analysis", "Missing value imputation, deduplication, and statistical profiling", 1300)

    draw2.rounded_rectangle([48, 125, 630, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((70, 145), "Data Cleaning Audit", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    clean_lines = [
        f"Raw rows loaded: {cleaning_report['raw_row_count']:,}",
        f"Cleaned rows exported: {cleaning_report['cleaned_row_count']:,}",
        f"Duplicate records removed: {cleaning_report['rows_removed']}",
        f"Missing 'director' imputed: {cleaning_report['missing_values_before'].get('director', 0)} → 0",
        f"Missing 'cast' imputed: {cleaning_report['missing_values_before'].get('cast', 0)} → 0",
        f"Missing 'date_added' parsed safely: {cleaning_report['missing_values_before'].get('date_added', 0)} NaT handled",
    ]
    for idx, line in enumerate(clean_lines):
        draw2.text((70, 195 + idx * 36), f"✓  {line}", fill=TEXT_PRIMARY if idx < 3 else GREEN_ACCENT, font=_load_font(17))

    draw2.rounded_rectangle([660, 125, 1252, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((682, 145), "Statistical Summary", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    rt = analysis_summary["movie_runtime_stats"]
    stat_lines = [
        f"Movie Share: {analysis_summary['movie_share_pct']}%  |  TV Show Share: {analysis_summary['show_share_pct']}%",
        f"Release Span: {analysis_summary['release_year_range']['min']} – {analysis_summary['release_year_range']['max']}",
        f"Peak Release Year: {analysis_summary['release_year_range']['peak_year']} ({analysis_summary['release_year_range']['peak_count']} titles)",
        f"Movie Runtime Mean ± SD: {rt['mean_min']} ± {rt['std_min']} min",
        f"Movie Runtime Range: {rt['min_min']} – {rt['max_min']} min (Median {rt['median_min']} min)",
        f"Single-Season TV Shows: {analysis_summary['tv_show_single_season_pct']}%",
    ]
    for idx, line in enumerate(stat_lines):
        draw2.text((682, 195 + idx * 36), f"•  {line}", fill=TEXT_PRIMARY, font=_load_font(17))

    chart_genres = Image.open(CHARTS_DIR / "03_top_genres.png").resize((580, 290))
    chart_countries = Image.open(CHARTS_DIR / "04_top_countries.png").resize((590, 290))
    img2.paste(chart_genres, (48, 475))
    img2.paste(chart_countries, (660, 475))
    img2.save(eda_path)
    saved.append(eda_path)

    # 3. Prediction Models output screenshot
    ml_path = screenshots_dir / "prediction_models_output.png"
    img3, draw3 = _new_canvas(1300, 780)
    _draw_header(draw3, "Prediction Models — Evaluation Summary", "Leak-free Content Type Classification & Movie Runtime Regression", 1300)

    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_summary["regression_task"]
    ridge = reg["ridge_regression"]
    base = reg["mean_baseline"]

    draw3.rounded_rectangle([48, 125, 635, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((70, 145), "Classification: Movie vs. TV Show", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((70, 185), f"Train: {clf['train_samples']}  |  Test: {clf['test_samples']}  (duration excluded to prevent leakage)", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((70, 225), f"Logistic Regression  →  Acc: {lr['accuracy']*100:.1f}%  |  F1: {lr['f1_score']*100:.1f}%", fill=GREEN_ACCENT, font=_load_font(18, bold=True))
    draw3.text((70, 262), f"Naive Bayes             →  Acc: {nb['accuracy']*100:.1f}%  |  F1: {nb['f1_score']*100:.1f}%", fill=TV_BLUE, font=_load_font(18, bold=True))
    draw3.text((70, 310), f"Confusion Matrix (LogReg): TN={lr['confusion_matrix']['tn']}, FP={lr['confusion_matrix']['fp']}, FN={lr['confusion_matrix']['fn']}, TP={lr['confusion_matrix']['tp']}", fill=TEXT_PRIMARY, font=_load_font(15))

    draw3.rounded_rectangle([660, 125, 1252, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((682, 145), "Regression: Movie Runtime (Minutes)", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((682, 185), f"Train: {reg['train_samples']} movies  |  Test: {reg['test_samples']} movies", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((682, 225), f"Ridge Regression  →  MAE: {ridge['mae_minutes']} min  |  RMSE: {ridge['rmse_minutes']} min", fill=AMBER_ACCENT, font=_load_font(18, bold=True))
    draw3.text((682, 262), f"Mean Baseline     →  MAE: {base['mae_minutes']} min  |  RMSE: {base['rmse_minutes']} min", fill=TEXT_MUTED, font=_load_font(17))
    draw3.text((682, 310), f"Ridge R² Score: {ridge['r2_score']}", fill=TEXT_PRIMARY, font=_load_font(17, bold=True))

    cm_preview = Image.open(CHARTS_DIR / "07_model_confusion_matrix.png").resize((585, 355))
    fi_preview = Image.open(CHARTS_DIR / "08_feature_importance.png").resize((590, 355))
    img3.paste(cm_preview, (48, 405))
    img3.paste(fi_preview, (660, 405))
    img3.save(ml_path)
    saved.append(ml_path)

    return saved


def export_all_visuals(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> dict[str, list[Path]]:
    """Export all 8 PNG charts and 3 visual output summary screenshots."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = [
        charts_dir / "01_content_type_mix.png",
        charts_dir / "02_yearly_release_trend.png",
        charts_dir / "03_top_genres.png",
        charts_dir / "04_top_countries.png",
        charts_dir / "05_ratings_distribution.png",
        charts_dir / "06_movie_runtime_distribution.png",
        charts_dir / "07_model_confusion_matrix.png",
        charts_dir / "08_feature_importance.png",
    ]

    export_content_type_chart(df, chart_paths[0])
    export_yearly_trend_chart(df, chart_paths[1])
    export_horizontal_bar_chart(
        explode_column_counts(df, "genres_list", "genre", top_n=10),
        "genre",
        "Top 10 Content Genres",
        "Most frequent categories across Netflix Movies & TV Shows",
        NETFLIX_RED,
        chart_paths[2],
    )
    export_horizontal_bar_chart(
        explode_column_counts(df, "countries_list", "country", top_n=10),
        "country",
        "Top 10 Producing Countries",
        "Countries with the highest title counts (multi-country productions counted per country)",
        TV_BLUE,
        chart_paths[3],
    )
    export_ratings_chart(df, chart_paths[4])
    export_runtime_histogram(df, chart_paths[5])
    export_confusion_matrix_chart(eval_summary, chart_paths[6])
    export_feature_importance_chart(eval_summary, chart_paths[7])

    screenshot_paths = export_output_screenshots(
        df,
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=eval_summary,
        screenshots_dir=screenshots_dir,
    )
    return {"charts": chart_paths, "screenshots": screenshot_paths}
