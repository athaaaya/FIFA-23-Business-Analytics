import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_handler import (
    generate_dummy_data,
    get_classification_targets,
    get_clustering_features,
    get_data_summary,
    get_regression_targets,
    load_file,
)
from ml_engine import run_classification, run_clustering, run_regression


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="FIFA 23 Player Analytics Dashboard",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
        color: #f9fafb;
    }
    .sub-title {
        color: #9ca3af;
        font-size: 0.98rem;
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.18rem;
        font-weight: 700;
        margin: 0.8rem 0 0.5rem 0;
        color: #f9fafb;
    }
    .small-note {
        color: #9ca3af;
        font-size: 0.86rem;
        line-height: 1.35;
    }
    .kpi-card {
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 16px 16px;
        box-shadow: 0 10px 26px rgba(0,0,0,0.18);
        min-height: 112px;
    }
    .kpi-label {
        color: #a1a1aa;
        font-size: 0.78rem;
        font-weight: 650;
        letter-spacing: 0.025em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        color: #ffffff;
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 0.25rem;
    }
    .kpi-help {
        color: #9ca3af;
        font-size: 0.78rem;
        line-height: 1.25;
    }
    .insight-card {
        background: rgba(17, 24, 39, 0.80);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 15px 17px;
        min-height: 112px;
    }
    .insight-title {
        color: #d1d5db;
        font-size: 0.88rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .insight-main {
        color: #f9fafb;
        font-size: 1.16rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }
    .insight-sub {
        color: #9ca3af;
        font-size: 0.80rem;
        line-height: 1.30;
    }
    .explain-box {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 12px 14px;
        color: #d1d5db;
        font-size: 0.91rem;
        line-height: 1.45;
        margin: 0.35rem 0 0.8rem 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 13px 15px;
        border-radius: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CONSTANTS + HELPERS
# =========================================================

ENGINEERED_COLUMNS = {
    "Value_EUR",
    "Value_Million",
    "Wage_EUR",
    "Wage_Thousand",
    "Release_Clause_EUR",
    "Release_Clause_Million",
    "Height_cm",
    "Weight_kg",
    "Position_Clean",
    "Best_Overall_Rating_Num",
    "Growth_Potential",
    "Value_per_Overall",
    "Wage_per_Overall",
    "Rating_Level",
    "Potential_Level",
    "Market_Value_Level",
}

FEATURE_ENGINEERING_NOTES = [
    {
        "Original column": "Value",
        "New column": "Value_EUR / Value_Million",
        "Purpose": "Converts market value text into numeric value for charts, correlation, and ML.",
    },
    {
        "Original column": "Wage",
        "New column": "Wage_EUR / Wage_Thousand",
        "Purpose": "Converts wage text into numeric wage for compensation analysis.",
    },
    {
        "Original column": "Release Clause",
        "New column": "Release_Clause_EUR / Release_Clause_Million",
        "Purpose": "Creates numeric release clause for transfer-cost comparison.",
    },
    {
        "Original column": "Height / Weight",
        "New column": "Height_cm / Weight_kg",
        "Purpose": "Extracts physical attributes as numeric variables.",
    },
    {
        "Original column": "Position",
        "New column": "Position_Clean",
        "Purpose": "Removes HTML tags and keeps readable position labels.",
    },
    {
        "Original column": "Overall / Potential / Value",
        "New column": "Rating_Level / Potential_Level / Market_Value_Level",
        "Purpose": "Creates safe classification targets for machine learning.",
    },
]


@st.cache_data(show_spinner="Loading and preparing data...")
def load_data(file):
    return load_file(file)


@st.cache_data(show_spinner="Preparing demo data...")
def load_demo_data():
    return generate_dummy_data(1000)


def safe_mean(df: pd.DataFrame, col: str):
    if col not in df.columns or df[col].dropna().empty:
        return np.nan
    return df[col].mean()


def safe_sum(df: pd.DataFrame, col: str):
    if col not in df.columns or df[col].dropna().empty:
        return np.nan
    return df[col].sum()


def fmt_number(x, decimals=0):
    if pd.isna(x):
        return "-"
    if decimals == 0:
        return f"{x:,.0f}"
    return f"{x:,.{decimals}f}"


def fmt_million(x, decimals=2):
    if pd.isna(x):
        return "-"
    return f"€{x:,.{decimals}f}M"


def fmt_thousand(x, decimals=1):
    if pd.isna(x):
        return "-"
    return f"€{x:,.{decimals}f}K"


def render_kpi(label: str, value: str, help_text: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(title: str, main: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">{title}</div>
            <div class="insight-main">{main}</div>
            <div class="insight-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_explain(text: str):
    st.markdown(f'<div class="explain-box">{text}</div>', unsafe_allow_html=True)


def available_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def top_record(df: pd.DataFrame, sort_col: str):
    if sort_col not in df.columns or df[sort_col].dropna().empty:
        return None
    tmp = df.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False)
    if tmp.empty:
        return None
    return tmp.iloc[0]


def correlation_strength(value):
    if pd.isna(value):
        return "not enough valid data", ""
    abs_val = abs(value)
    if abs_val >= 0.70:
        strength = "strong"
    elif abs_val >= 0.40:
        strength = "moderate"
    elif abs_val >= 0.20:
        strength = "weak"
    else:
        strength = "very weak"
    direction = "positive" if value > 0 else "negative" if value < 0 else "neutral"
    return strength, direction


def make_correlation_heatmap(df: pd.DataFrame, cols: list[str], title: str = "Correlation Matrix"):
    if len(cols) < 2:
        st.info("At least two numeric columns are required for correlation analysis.")
        return
    corr = df[cols].corr(numeric_only=True).round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title=title,
        aspect="auto",
    )
    fig.update_layout(height=520, margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)


def build_transfer_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Name", "Age", "Overall", "Potential", "Growth_Potential", "Value_Million"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    rec = df.dropna(subset=["Age", "Overall", "Potential", "Growth_Potential", "Value_Million"]).copy()
    rec = rec[rec["Value_Million"] > 0].copy()
    if rec.empty:
        return pd.DataFrame()

    if "Wage_Thousand" not in rec.columns:
        rec["Wage_Thousand"] = np.nan

    rec["Opportunity_Score"] = (
        rec["Potential"] * 0.45
        + rec["Growth_Potential"].clip(lower=0) * 2.20
        + (30 - rec["Age"]).clip(lower=0) * 0.70
        + rec["Overall"] * 0.18
        - np.log1p(rec["Value_Million"]) * 3.00
        - np.log1p(rec["Wage_Thousand"].fillna(0)) * 1.10
    ).round(2)

    def timing(row):
        age = row["Age"]
        overall = row["Overall"]
        potential = row["Potential"]
        growth = row["Growth_Potential"]
        value = row["Value_Million"]
        wage = row.get("Wage_Thousand", np.nan)

        if age <= 23 and potential >= 80 and growth >= 6 and value <= 25:
            return "Buy now"
        if age <= 25 and potential >= 78 and growth >= 4 and value <= 40:
            return "Shortlist for next window"
        if overall >= 84 and potential >= 84:
            return "Premium target"
        if age <= 21 and potential >= 75 and overall < 75:
            return "Scout and monitor"
        if pd.notna(wage) and wage > 200 and overall < 84:
            return "Check wage efficiency"
        return "Review by budget"

    def rationale(row):
        if row["Buy_Timing"] == "Buy now":
            return "High potential, strong growth room, and value is still manageable."
        if row["Buy_Timing"] == "Shortlist for next window":
            return "Good development profile; monitor price and role fit."
        if row["Buy_Timing"] == "Premium target":
            return "Ready for immediate impact, but requires larger budget."
        if row["Buy_Timing"] == "Scout and monitor":
            return "Young player with upside; validate minutes, consistency, and fit."
        if row["Buy_Timing"] == "Check wage efficiency":
            return "Wage may be high relative to current rating."
        return "Use filters and position needs before prioritizing."

    rec["Buy_Timing"] = rec.apply(timing, axis=1)
    rec["Recommendation_Rationale"] = rec.apply(rationale, axis=1)

    cols = available_cols(
        rec,
        [
            "Name",
            "Age",
            "Nationality",
            "Club",
            "Position_Clean",
            "Overall",
            "Potential",
            "Growth_Potential",
            "Value_Million",
            "Wage_Thousand",
            "Opportunity_Score",
            "Buy_Timing",
            "Recommendation_Rationale",
        ],
    )
    return rec.sort_values("Opportunity_Score", ascending=False)[cols]


def describe_top_features(feature_importance: dict, max_features: int = 3) -> str:
    if not feature_importance:
        return "Feature importance is not available for this model."
    top = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:max_features]
    return ", ".join([f"{name} ({score:.3f})" for name, score in top])


def interpret_r2(r2: float) -> str:
    if r2 >= 0.75:
        return "The model explains most of the variation in the target."
    if r2 >= 0.45:
        return "The model gives a useful baseline, but there is still unexplained variation."
    if r2 >= 0.10:
        return "The model captures some signal, but should not be used as the only basis for decisions."
    return "The model is weak for this target with the current features."


def build_cluster_interpretation(cluster_stats: pd.DataFrame) -> pd.DataFrame:
    if cluster_stats.empty:
        return pd.DataFrame()

    rows = []
    overall_mean = cluster_stats["Overall"].mean() if "Overall" in cluster_stats.columns else np.nan
    value_mean = cluster_stats["Value_Million"].mean() if "Value_Million" in cluster_stats.columns else np.nan
    age_mean = cluster_stats["Age"].mean() if "Age" in cluster_stats.columns else np.nan

    for cluster_id, row in cluster_stats.iterrows():
        avg_overall = row.get("Overall", np.nan)
        avg_potential = row.get("Potential", np.nan)
        avg_growth = row.get("Growth_Potential", np.nan)
        avg_value = row.get("Value_Million", np.nan)
        avg_age = row.get("Age", np.nan)

        if pd.notna(avg_overall) and pd.notna(avg_value) and avg_overall >= overall_mean and avg_value >= value_mean:
            segment = "Premium / established players"
            action = "Use for immediate performance; validate cost and wage impact."
        elif pd.notna(avg_age) and pd.notna(avg_growth) and avg_age <= age_mean and avg_growth >= 4:
            segment = "Development prospects"
            action = "Prioritize scouting and early negotiation before value increases."
        elif pd.notna(avg_overall) and pd.notna(avg_value) and avg_overall >= overall_mean and avg_value < value_mean:
            segment = "Value opportunity"
            action = "Good candidates for efficient buying if position fit is strong."
        else:
            segment = "Squad depth / monitoring pool"
            action = "Review only when budget, position need, or contract timing is favorable."

        rows.append(
            {
                "Cluster": cluster_id,
                "Segment": segment,
                "Avg Age": round(avg_age, 2) if pd.notna(avg_age) else "-",
                "Avg Overall": round(avg_overall, 2) if pd.notna(avg_overall) else "-",
                "Avg Potential": round(avg_potential, 2) if pd.notna(avg_potential) else "-",
                "Avg Growth": round(avg_growth, 2) if pd.notna(avg_growth) else "-",
                "Avg Value (€M)": round(avg_value, 2) if pd.notna(avg_value) else "-",
                "Suggested action": action,
            }
        )
    return pd.DataFrame(rows)


# =========================================================
# SIDEBAR: LOAD DATA
# =========================================================

with st.sidebar:
    st.title("FIFA 23 Analytics")
    st.caption("Executive dashboard and ML analytics")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload dataset CSV / Excel",
        type=["csv", "xlsx", "xls"],
        help="For this project, upload FIFA23_official_data.csv",
    )

    use_demo = st.checkbox("Use demo data", value=False)

    st.markdown("---")
    st.subheader("ML Analysis")
    ml_type = st.radio(
        "Analysis type",
        ["Klasifikasi", "Prediksi / Regresi", "Clustering"],
        index=0,
    )


if uploaded is not None:
    df_raw = load_data(uploaded)
    st.sidebar.success(f"File loaded: {len(df_raw):,} rows")
elif use_demo:
    df_raw = load_demo_data()
    st.sidebar.info("Using demo data")
else:
    st.info("Upload FIFA23_official_data.csv, or enable demo data from the sidebar.")
    st.stop()


# =========================================================
# SIDEBAR: FILTERS
# =========================================================

with st.sidebar:
    st.markdown("---")
    st.subheader("Dashboard Filters")

    df_filtered = df_raw.copy()

    filter_cat_cols = available_cols(
        df_raw,
        [
            "Rating_Level",
            "Potential_Level",
            "Market_Value_Level",
            "Preferred Foot",
            "Position_Clean",
            "Work Rate",
            "Real Face",
        ],
    )

    for col in filter_cat_cols:
        values = sorted(df_raw[col].dropna().astype(str).unique().tolist())
        selected = st.multiselect(col, values, default=values, key=f"filter_{col}")
        if selected:
            df_filtered = df_filtered[df_filtered[col].astype(str).isin(selected)]

    if "Nationality" in df_raw.columns:
        top_nations = df_raw["Nationality"].value_counts().head(25).index.astype(str).tolist()
        selected_nations = st.multiselect("Nationality - top 25", top_nations, default=[])
        if selected_nations:
            df_filtered = df_filtered[df_filtered["Nationality"].astype(str).isin(selected_nations)]

    if "Club" in df_raw.columns:
        top_clubs = df_raw["Club"].value_counts().head(30).index.astype(str).tolist()
        selected_clubs = st.multiselect("Club - top 30 by player count", top_clubs, default=[])
        if selected_clubs:
            df_filtered = df_filtered[df_filtered["Club"].astype(str).isin(selected_clubs)]

    for col in ["Age", "Overall", "Potential", "Value_Million", "Wage_Thousand"]:
        if col in df_raw.columns and pd.api.types.is_numeric_dtype(df_raw[col]):
            col_min = float(np.nanmin(df_raw[col]))
            col_max = float(np.nanmax(df_raw[col]))
            if np.isfinite(col_min) and np.isfinite(col_max) and col_min < col_max:
                selected_range = st.slider(
                    col,
                    min_value=col_min,
                    max_value=col_max,
                    value=(col_min, col_max),
                    key=f"slider_{col}",
                )
                df_filtered = df_filtered[
                    (df_filtered[col] >= selected_range[0])
                    & (df_filtered[col] <= selected_range[1])
                ]

    st.markdown(f"**Active data:** {len(df_filtered):,} rows")


if df_filtered.empty:
    st.warning("The current filters return no rows. Reduce the filters in the sidebar.")
    st.stop()

summary = get_data_summary(df_filtered)
raw_cols = [c for c in df_filtered.columns if c not in ENGINEERED_COLUMNS]
engineered_cols = [c for c in df_filtered.columns if c in ENGINEERED_COLUMNS]
updated_default_cols = available_cols(
    df_filtered,
    [
        "Name",
        "Age",
        "Nationality",
        "Club",
        "Overall",
        "Potential",
        "Growth_Potential",
        "Value_Million",
        "Wage_Thousand",
        "Preferred Foot",
        "Position_Clean",
        "Rating_Level",
        "Potential_Level",
        "Market_Value_Level",
    ],
)


# =========================================================
# HEADER
# =========================================================

st.markdown('<div class="main-title">FIFA 23 Player Market & Performance Analytics</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-title">Executive dashboard | ML analysis: <b>{ml_type}</b> | Active data: <b>{len(df_filtered):,}</b> of <b>{len(df_raw):,}</b> players</div>',
    unsafe_allow_html=True,
)


# =========================================================
# TABS
# =========================================================

tab_dashboard, tab_data, tab_corr, tab_insight, tab_ml = st.tabs(
    [
        "Executive Dashboard",
        "Data",
        "Correlation & EDA",
        "Business Insight",
        ml_type,
    ]
)


# =========================================================
# TAB 1: EXECUTIVE DASHBOARD
# =========================================================

with tab_dashboard:
    st.markdown('<div class="section-title">Executive KPI Overview</div>', unsafe_allow_html=True)

    total_players = len(df_filtered)
    avg_overall = safe_mean(df_filtered, "Overall")
    avg_potential = safe_mean(df_filtered, "Potential")
    avg_value_m = safe_mean(df_filtered, "Value_Million")
    total_value_m = safe_sum(df_filtered, "Value_Million")
    avg_wage_k = safe_mean(df_filtered, "Wage_Thousand")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi("Total Players", fmt_number(total_players), "players after active filters")
    with k2:
        render_kpi("Avg Overall", fmt_number(avg_overall, 1), "current performance level")
    with k3:
        render_kpi("Avg Potential", fmt_number(avg_potential, 1), "future performance ceiling")
    with k4:
        render_kpi("Avg Value", fmt_million(avg_value_m), "average market value")
    with k5:
        render_kpi("Total Market Value", fmt_million(total_value_m), "combined player value")
    with k6:
        render_kpi("Avg Wage", fmt_thousand(avg_wage_k), "average weekly wage")

    st.markdown('<div class="section-title">Key Highlights</div>', unsafe_allow_html=True)
    i1, i2, i3, i4 = st.columns(4)

    best_player = top_record(df_filtered, "Overall")
    most_valuable = top_record(df_filtered, "Value_Million")
    rec_board = build_transfer_recommendations(df_filtered)

    bargain_text = "-"
    bargain_sub = ""
    if not rec_board.empty:
        row = rec_board.iloc[0]
        bargain_text = str(row.get("Name", "-"))
        bargain_sub = f"{row.get('Buy_Timing', '-')} | score {row.get('Opportunity_Score', '-')}"

    top_nation = None
    top_nation_sub = ""
    if "Nationality" in df_filtered.columns:
        vc = df_filtered["Nationality"].astype(str).value_counts()
        if not vc.empty:
            top_nation = vc.index[0]
            top_nation_sub = f"{vc.iloc[0]:,} players"

    with i1:
        if best_player is not None:
            render_insight(
                "Best Overall Player",
                str(best_player.get("Name", "-")),
                f"Overall {best_player.get('Overall', '-')} | {best_player.get('Club', '-')}",
            )
        else:
            render_insight("Best Overall Player", "-", "Overall column not available")
    with i2:
        if most_valuable is not None:
            render_insight(
                "Most Valuable Player",
                str(most_valuable.get("Name", "-")),
                f"Value {fmt_million(most_valuable.get('Value_Million', np.nan))} | Overall {most_valuable.get('Overall', '-')}",
            )
        else:
            render_insight("Most Valuable Player", "-", "Value column not available")
    with i3:
        render_insight("Top Transfer Opportunity", bargain_text, bargain_sub)
    with i4:
        render_insight("Top Nationality", str(top_nation) if top_nation else "-", top_nation_sub)

    st.markdown('<div class="section-title">Visual Summary</div>', unsafe_allow_html=True)
    render_explain(
        "This section summarizes the player pool from three angles: value versus performance, player quality distribution, and club-level market concentration. Use the sidebar filters to narrow the analysis by age, rating, nationality, club, or market segment."
    )

    c1, c2 = st.columns([1.15, 0.85])

    with c1:
        if {"Overall", "Value_Million"}.issubset(df_filtered.columns):
            color_col = "Rating_Level" if "Rating_Level" in df_filtered.columns else None
            size_col = "Potential" if "Potential" in df_filtered.columns else None
            hover_cols = available_cols(df_filtered, ["Name", "Club", "Nationality", "Age", "Potential", "Position_Clean"])
            fig = px.scatter(
                df_filtered,
                x="Overall",
                y="Value_Million",
                color=color_col,
                size=size_col,
                hover_data=hover_cols,
                opacity=0.66,
                title="Market Value vs Overall Rating",
            )
            fig.add_vline(x=df_filtered["Overall"].median(), line_dash="dash", opacity=0.55)
            fig.add_hline(y=df_filtered["Value_Million"].median(), line_dash="dash", opacity=0.55)
            fig.update_layout(height=480, yaxis_title="Value (€ Million)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Players below the horizontal median line with strong rating or potential may indicate cost-efficient opportunities.")
        else:
            st.info("Overall and Value_Million columns are required for this chart.")

    with c2:
        if "Rating_Level" in df_filtered.columns:
            rating_counts = df_filtered["Rating_Level"].astype(str).value_counts().reset_index()
            rating_counts.columns = ["Rating Level", "Count"]
            fig = px.pie(
                rating_counts,
                names="Rating Level",
                values="Count",
                hole=0.45,
                title="Player Distribution by Rating Level",
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This shows how the active dataset is split across rating tiers.")
        elif "Overall" in df_filtered.columns:
            fig = px.histogram(df_filtered, x="Overall", nbins=35, title="Distribution of Overall Rating")
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Rating_Level or Overall column is required for this chart.")

    c3, c4 = st.columns(2)

    with c3:
        if {"Club", "Value_Million"}.issubset(df_filtered.columns):
            club_value = (
                df_filtered.dropna(subset=["Club", "Value_Million"])
                .groupby("Club", as_index=False)["Value_Million"]
                .sum()
                .sort_values("Value_Million", ascending=False)
                .head(15)
            )
            fig = px.bar(
                club_value.sort_values("Value_Million"),
                x="Value_Million",
                y="Club",
                orientation="h",
                title="Top 15 Clubs by Total Market Value",
                labels={"Value_Million": "Total Value (€M)"},
            )
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This helps identify clubs with the highest concentration of market value.")
        else:
            st.info("Club and Value_Million columns are required for this chart.")

    with c4:
        if {"Age", "Overall"}.issubset(df_filtered.columns):
            age_overall = (
                df_filtered.dropna(subset=["Age", "Overall"])
                .groupby("Age", as_index=False)
                .agg(Avg_Overall=("Overall", "mean"), Player_Count=("Overall", "count"))
            )
            fig = px.line(
                age_overall,
                x="Age",
                y="Avg_Overall",
                markers=True,
                title="Average Overall by Age",
                hover_data=["Player_Count"],
            )
            fig.update_layout(height=450, yaxis_title="Average Overall")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Use this chart to see which age ranges tend to have stronger current performance.")
        else:
            st.info("Age and Overall columns are required for this chart.")

    st.markdown('<div class="section-title">Quick Correlation Review</div>', unsafe_allow_html=True)
    render_explain(
        "Correlation shows the linear relationship between numeric attributes. Values close to +1 indicate that two attributes tend to increase together; values close to -1 indicate the opposite direction; values near 0 indicate a weak linear relationship."
    )
    default_corr_cols = available_cols(
        df_filtered,
        [
            "Age",
            "Overall",
            "Potential",
            "Growth_Potential",
            "Special",
            "Value_Million",
            "Wage_Thousand",
            "Release_Clause_Million",
            "International Reputation",
            "Skill Moves",
            "Weak Foot",
            "Height_cm",
            "Weight_kg",
        ],
    )
    make_correlation_heatmap(df_filtered, default_corr_cols, "Correlation of Key Player Attributes")


# =========================================================
# TAB 2: DATA
# =========================================================

with tab_data:
    st.subheader("Data Preview")
    render_explain(
        "Two data views are provided: the original source columns and the feature-engineered version used for analysis, visualization, and machine learning. Filters from the sidebar are applied to both views."
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Rows", f"{len(df_filtered):,}")
    d2.metric("Original Columns", len(raw_cols))
    d3.metric("Updated Columns", len(df_filtered.columns))
    d4.metric("Engineered Features", len(engineered_cols))

    original_tab, updated_tab, engineering_tab = st.tabs(
        ["Original Dataset", "Updated Dataset", "Feature Engineering Notes"]
    )

    with original_tab:
        st.markdown("**Original source columns**")
        raw_default = available_cols(
            df_filtered,
            ["ID", "Name", "Age", "Nationality", "Overall", "Potential", "Club", "Value", "Wage", "Preferred Foot", "Position", "Height", "Weight"],
        )
        if not raw_default:
            raw_default = raw_cols[: min(12, len(raw_cols))]
        selected_raw_cols = st.multiselect(
            "Select original columns",
            raw_cols,
            default=raw_default,
            key="raw_cols_select",
        )
        if selected_raw_cols:
            st.dataframe(df_filtered[selected_raw_cols], use_container_width=True, height=430)
        else:
            st.warning("Select at least one original column.")

    with updated_tab:
        st.markdown("**Feature-engineered dataset**")
        updated_options = [c for c in df_filtered.columns if c in updated_default_cols or c in engineered_cols or c in raw_cols]
        selected_cols = st.multiselect(
            "Select updated columns",
            df_filtered.columns.tolist(),
            default=updated_default_cols if updated_default_cols else df_filtered.columns[: min(12, len(df_filtered.columns))].tolist(),
            key="updated_cols_select",
        )
        if selected_cols:
            st.dataframe(df_filtered[selected_cols], use_container_width=True, height=430)
        else:
            st.warning("Select at least one updated column.")

    with engineering_tab:
        st.markdown("**Feature engineering summary**")
        st.dataframe(pd.DataFrame(FEATURE_ENGINEERING_NOTES), use_container_width=True, height=300)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Data Types")
            dtype_df = pd.DataFrame({"Column": list(summary["dtypes"].keys()), "Type": list(summary["dtypes"].values())})
            st.dataframe(dtype_df, use_container_width=True, height=300)

        with c2:
            st.subheader("Missing Values")
            if summary["missing_values"]:
                mv_df = pd.DataFrame(
                    {
                        "Column": list(summary["missing_values"].keys()),
                        "Missing Count": list(summary["missing_values"].values()),
                        "Missing (%)": [summary["missing_pct"][c] for c in summary["missing_values"].keys()],
                    }
                ).sort_values("Missing Count", ascending=False)
                st.dataframe(mv_df, use_container_width=True, height=300)
            else:
                st.success("No missing values in the active data.")

    csv = df_filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download Active Dataset", csv, file_name="fifa23_filtered.csv", mime="text/csv")


# =========================================================
# TAB 3: CORRELATION & EDA
# =========================================================

with tab_corr:
    st.subheader("Correlation & Exploratory Data Analysis")
    render_explain(
        "Use this page to understand how numeric attributes relate to each other and how player attributes are distributed. This helps validate assumptions before using the data for business decisions or ML models."
    )

    numeric_cols = summary["numeric_cols"]
    cat_cols = summary["categorical_cols"]

    st.markdown("**Correlation Explorer**")
    if len(numeric_cols) >= 2:
        default_x = "Overall" if "Overall" in numeric_cols else numeric_cols[0]
        default_y = "Value_Million" if "Value_Million" in numeric_cols else numeric_cols[1]
        e1, e2, e3 = st.columns([1, 1, 1])
        x_col = e1.selectbox("Attribute X", numeric_cols, index=numeric_cols.index(default_x), key="corr_x")
        y_col = e2.selectbox("Attribute Y", numeric_cols, index=numeric_cols.index(default_y), key="corr_y")
        color_options = ["None"] + available_cols(
            df_filtered,
            ["Rating_Level", "Potential_Level", "Market_Value_Level", "Position_Clean", "Preferred Foot"],
        )
        color_by = e3.selectbox("Color by", color_options, key="corr_color")
        color_arg = None if color_by == "None" else color_by

        corr_value = df_filtered[[x_col, y_col]].corr().iloc[0, 1]
        strength, direction = correlation_strength(corr_value)
        m1, m2, m3 = st.columns(3)
        m1.metric("Pearson Correlation", f"{corr_value:.3f}" if pd.notna(corr_value) else "-")
        m2.metric("Strength", strength.title() if strength else "-")
        m3.metric("Direction", direction.title() if direction else "-")

        if pd.notna(corr_value):
            render_explain(
                f"Interpretation: <b>{x_col}</b> and <b>{y_col}</b> have a <b>{strength} {direction}</b> linear relationship in the active dataset. Correlation is useful for reading patterns, but it does not prove causation."
            )

        hover_cols = available_cols(df_filtered, ["Name", "Club", "Nationality", "Age", "Overall", "Potential", "Value_Million"])
        fig = px.scatter(
            df_filtered,
            x=x_col,
            y=y_col,
            color=color_arg,
            hover_data=hover_cols,
            opacity=0.62,
            title=f"Relationship between {x_col} and {y_col}",
        )
        fig.update_layout(height=480)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each point represents a player. Use color grouping to see whether segments behave differently.")
    else:
        st.info("At least two numeric columns are required for correlation analysis.")

    st.markdown("**Custom Correlation Matrix**")
    render_explain(
        "The matrix compares multiple numeric attributes at once. Darker positive or negative cells indicate stronger relationships."
    )
    preferred_corr = available_cols(
        df_filtered,
        [
            "Age",
            "Overall",
            "Potential",
            "Growth_Potential",
            "Special",
            "Value_Million",
            "Wage_Thousand",
            "Release_Clause_Million",
            "International Reputation",
            "Weak Foot",
            "Skill Moves",
            "Height_cm",
            "Weight_kg",
        ],
    )
    selected_corr_cols = st.multiselect("Select attributes for correlation", numeric_cols, default=preferred_corr[:10])
    make_correlation_heatmap(df_filtered, selected_corr_cols, "Custom Correlation Matrix")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Numeric Distribution**")
        if numeric_cols:
            default_num = "Overall" if "Overall" in numeric_cols else numeric_cols[0]
            chosen_num = st.selectbox("Numeric column", numeric_cols, index=numeric_cols.index(default_num), key="eda_num")
            fig = px.histogram(df_filtered, x=chosen_num, nbins=40, title=f"Distribution of {chosen_num}")
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This chart shows concentration, spread, and potential outliers for the selected numeric attribute.")
        else:
            st.info("No numeric columns are available.")

    with c2:
        st.markdown("**Categorical Frequency**")
        safe_cat_cols = [c for c in cat_cols if df_filtered[c].nunique(dropna=True) <= 80]
        if safe_cat_cols:
            default_cat = "Position_Clean" if "Position_Clean" in safe_cat_cols else safe_cat_cols[0]
            chosen_cat = st.selectbox("Categorical column", safe_cat_cols, index=safe_cat_cols.index(default_cat), key="eda_cat")
            vc = df_filtered[chosen_cat].astype(str).value_counts().head(20).reset_index()
            vc.columns = [chosen_cat, "Count"]
            fig = px.bar(vc, x=chosen_cat, y="Count", title=f"Top categories: {chosen_cat}")
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This chart highlights the most common categories in the active dataset.")
        else:
            st.info("No suitable categorical columns are available for a bar chart.")


# =========================================================
# TAB 4: BUSINESS INSIGHT
# =========================================================

with tab_insight:
    st.subheader("Business Insight")
    render_explain(
        "This page translates player attributes into transfer-oriented recommendations. The goal is to identify who should be prioritized, who should be monitored, and which players may require a premium budget."
    )

    rec_board = build_transfer_recommendations(df_filtered)
    if not rec_board.empty:
        buy_now = rec_board[rec_board["Buy_Timing"] == "Buy now"]
        next_window = rec_board[rec_board["Buy_Timing"] == "Shortlist for next window"]
        premium = rec_board[rec_board["Buy_Timing"] == "Premium target"]
        monitor = rec_board[rec_board["Buy_Timing"] == "Scout and monitor"]

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_insight("Buy Now Candidates", f"{len(buy_now):,}", "high potential and manageable value")
        with b2:
            render_insight("Next Window Shortlist", f"{len(next_window):,}", "good profile, monitor timing and price")
        with b3:
            render_insight("Premium Targets", f"{len(premium):,}", "ready players with higher budget need")
        with b4:
            render_insight("Scout & Monitor", f"{len(monitor):,}", "young upside players for tracking")

        st.markdown("**Recommended Transfer Board**")
        render_explain(
            "Ranking is based on potential, growth room, age, market value, and wage efficiency. Use <b>Buy_Timing</b> as the first decision guide, then validate position need and budget."
        )
        st.dataframe(rec_board.head(25), use_container_width=True, height=430)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Development Bargains**")
            dev = rec_board[
                rec_board["Buy_Timing"].isin(["Buy now", "Shortlist for next window", "Scout and monitor"])
            ]
            st.dataframe(dev.head(12), use_container_width=True, height=340)
            st.caption("Use this list for early negotiation or scouting focus before market value increases.")

        with c2:
            st.markdown("**Immediate Impact / Premium Pool**")
            if {"Overall", "Potential"}.issubset(df_filtered.columns):
                immediate = df_filtered.dropna(subset=["Overall", "Potential"]).copy()
                immediate = immediate[immediate["Overall"] >= 82]
                cols = available_cols(
                    immediate,
                    ["Name", "Age", "Nationality", "Club", "Position_Clean", "Overall", "Potential", "Value_Million", "Wage_Thousand"],
                )
                st.dataframe(immediate.sort_values(["Overall", "Potential"], ascending=False)[cols].head(12), use_container_width=True, height=340)
                st.caption("Use this pool when the decision priority is immediate performance rather than long-term resale value.")

        st.markdown("**Recommended Decision Logic**")
        decision_logic = pd.DataFrame(
            [
                {
                    "Decision": "Buy now",
                    "When to use": "Young or developing player with high potential, clear growth room, and manageable value.",
                    "Business use": "Secure before price increases.",
                },
                {
                    "Decision": "Shortlist for next window",
                    "When to use": "Profile is attractive but timing, budget, or squad need is not immediate.",
                    "Business use": "Track price movement and contract situation.",
                },
                {
                    "Decision": "Premium target",
                    "When to use": "High overall and high potential, usually expensive but ready to contribute.",
                    "Business use": "Use only when immediate performance impact is the priority.",
                },
                {
                    "Decision": "Scout and monitor",
                    "When to use": "Young player with upside but current rating is still developing.",
                    "Business use": "Validate consistency before investment.",
                },
            ]
        )
        st.dataframe(decision_logic, use_container_width=True, height=230)
    else:
        st.info("Business recommendations require Name, Age, Overall, Potential, Growth_Potential, and Value_Million columns.")


# =========================================================
# TAB 5: ML
# =========================================================

with tab_ml:
    if ml_type == "Klasifikasi":
        st.subheader("Klasifikasi")
        render_explain(
            "Purpose: classify players into business-relevant groups such as rating level, potential level, or market value level. This is useful for automated player profiling and screening. Continuous numeric targets such as Overall are excluded from this dropdown."
        )

        target_options = get_classification_targets(df_filtered)
        if not target_options:
            st.warning("No safe classification target is available for the current data/filter.")
        else:
            default_target = "Rating_Level" if "Rating_Level" in target_options else target_options[0]
            c1, c2, c3 = st.columns(3)
            target_col = c1.selectbox("Classification target", target_options, index=target_options.index(default_target))
            model_name = c2.selectbox("Model", ["Random Forest", "Logistic Regression", "SVM"], index=0)
            test_pct = c3.slider("Test data size (%)", 10, 40, 20, step=5)
            test_size = test_pct / 100

            st.markdown("**Target Distribution**")
            st.dataframe(df_filtered[target_col].astype(str).value_counts().rename_axis("Class").reset_index(name="Count"), use_container_width=True)

            if st.button("Run Classification", type="primary"):
                with st.spinner("Training classification model..."):
                    try:
                        result = run_classification(df_filtered, target_col, model_name, test_size)

                        r1, r2, r3, r4 = st.columns(4)
                        r1.metric("Accuracy", f"{result['accuracy'] * 100:.1f}%")
                        r2.metric("Training Data", f"{result['train_size']:,}")
                        r3.metric("Test Data", f"{result['test_size']:,}")
                        r4.metric("Classes", len(result["classes"]))

                        top_features = describe_top_features(result["feature_importance"])
                        render_explain(
                            f"Model insight: the model predicts <b>{target_col}</b> with <b>{result['accuracy'] * 100:.1f}%</b> accuracy on the test set. Main drivers identified by the model: <b>{top_features}</b>."
                        )

                        c1, c2 = st.columns(2)

                        with c1:
                            labels = [str(x) for x in result["classes"]]
                            fig = px.imshow(
                                result["confusion_matrix"],
                                x=labels,
                                y=labels,
                                text_auto=True,
                                labels=dict(x="Predicted", y="Actual"),
                                title="Confusion Matrix",
                            )
                            fig.update_layout(height=420)
                            st.plotly_chart(fig, use_container_width=True)
                            st.caption("Correct predictions are concentrated on the diagonal line.")

                        with c2:
                            if result["feature_importance"]:
                                fi = pd.DataFrame(result["feature_importance"].items(), columns=["Feature", "Importance"])
                                fi = fi.sort_values("Importance", ascending=True).tail(15)
                                fig = px.bar(fi, x="Importance", y="Feature", orientation="h", title="Feature Importance")
                                fig.update_layout(height=420)
                                st.plotly_chart(fig, use_container_width=True)
                                st.caption("Higher values indicate features that contribute more to the model decision.")
                            else:
                                st.info("This model does not provide feature importance.")

                        st.markdown("**Classification Report**")
                        report_df = pd.DataFrame(result["report"]).T.round(3)
                        st.dataframe(report_df, use_container_width=True)

                        with st.expander("Features used by the model"):
                            st.write(result["features_used"])

                    except Exception as e:
                        st.error(f"Error: {e}")

    elif ml_type == "Prediksi / Regresi":
        st.subheader("Prediksi / Regresi")
        render_explain(
            "Purpose: estimate a numeric player attribute such as market value, overall rating, wage, or release clause. This helps build a baseline for valuation and performance forecasting. Categorical columns are excluded from the target dropdown."
        )

        target_options = get_regression_targets(df_filtered)
        if not target_options:
            st.warning("No safe regression target is available for the current data/filter.")
        else:
            default_target = "Value_EUR" if "Value_EUR" in target_options else ("Overall" if "Overall" in target_options else target_options[0])
            c1, c2, c3 = st.columns(3)
            target_col = c1.selectbox("Prediction target", target_options, index=target_options.index(default_target))
            model_name = c2.selectbox("Model", ["Random Forest", "Linear Regression"], index=0)
            test_pct = c3.slider("Test data size (%)", 10, 40, 20, step=5)
            test_size = test_pct / 100

            if st.button("Run Prediction", type="primary"):
                with st.spinner("Training regression model..."):
                    try:
                        result = run_regression(df_filtered, target_col, model_name, test_size)

                        r1, r2, r3, r4 = st.columns(4)
                        r1.metric("R² Score", f"{result['r2']:.4f}")
                        r2.metric("RMSE", f"{result['rmse']:,.2f}")
                        r3.metric("MAE", f"{result['mae']:,.2f}")
                        r4.metric("Test Data", f"{result['test_size']:,}")

                        top_features = describe_top_features(result["feature_importance"])
                        render_explain(
                            f"Model insight: {interpret_r2(result['r2'])} Main drivers identified by the model: <b>{top_features}</b>. Use RMSE and MAE to understand typical prediction error."
                        )

                        c1, c2 = st.columns(2)

                        with c1:
                            actual = result["y_actual"]
                            pred = result["y_predicted"]
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(x=actual, y=pred, mode="markers", name="Data", opacity=0.6))
                            mn = min(min(actual), min(pred))
                            mx = max(max(actual), max(pred))
                            fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Perfect prediction"))
                            fig.update_layout(title="Actual vs Predicted", xaxis_title="Actual", yaxis_title="Predicted", height=420)
                            st.plotly_chart(fig, use_container_width=True)
                            st.caption("Points closer to the diagonal line indicate better prediction accuracy.")

                        with c2:
                            if result["feature_importance"]:
                                fi = pd.DataFrame(result["feature_importance"].items(), columns=["Feature", "Importance"])
                                fi = fi.sort_values("Importance", ascending=True).tail(15)
                                fig = px.bar(fi, x="Importance", y="Feature", orientation="h", title="Feature Importance")
                                fig.update_layout(height=420)
                                st.plotly_chart(fig, use_container_width=True)
                                st.caption("Higher values indicate stronger influence on the predicted target.")
                            else:
                                st.info("This model does not provide feature importance.")

                        residuals = [a - p for a, p in zip(result["y_actual"], result["y_predicted"])]
                        fig = px.scatter(x=result["y_predicted"], y=residuals, labels={"x": "Predicted", "y": "Residual"}, title="Residual Plot")
                        fig.add_hline(y=0, line_dash="dash")
                        fig.update_layout(height=380)
                        st.plotly_chart(fig, use_container_width=True)
                        st.caption("Residuals should be distributed around zero. Clear patterns may indicate missing features or model bias.")

                        with st.expander("Features used by the model"):
                            st.write(result["features_used"])

                    except Exception as e:
                        st.error(f"Error: {e}")

    elif ml_type == "Clustering":
        st.subheader("Clustering K-Means")
        render_explain(
            "Purpose: segment players into similar groups based on selected numeric features. This helps stakeholders separate premium players, development prospects, value opportunities, and monitoring pools."
        )

        feature_options = get_clustering_features(df_filtered)
        if len(feature_options) < 2:
            st.warning("At least two numeric features are required for clustering.")
        else:
            default_features = available_cols(df_filtered, ["Age", "Overall", "Potential", "Growth_Potential", "Value_Million", "Wage_Thousand"])
            feature_cols = st.multiselect("Clustering features", feature_options, default=default_features[:6])

            max_k = min(10, max(2, len(df_filtered) - 1))
            n_clusters = st.slider("Number of clusters (K)", 2, max_k, min(3, max_k))

            if st.button("Run Clustering", type="primary"):
                with st.spinner("Running K-Means clustering..."):
                    try:
                        result = run_clustering(df_filtered, n_clusters, feature_cols)

                        r1, r2, r3, r4 = st.columns(4)
                        r1.metric("Clusters", result["n_clusters"])
                        r2.metric("Silhouette Score", f"{result['silhouette_score']:.4f}")
                        r3.metric("Features", len(result["features_used"]))
                        r4.metric("Total Data", f"{len(result['labels']):,}")

                        if result["silhouette_score"] >= 0.50:
                            cluster_quality = "clear separation between clusters"
                        elif result["silhouette_score"] >= 0.25:
                            cluster_quality = "moderate separation between clusters"
                        else:
                            cluster_quality = "weak separation; review selected features or K"
                        render_explain(
                            f"Cluster insight: the silhouette score indicates <b>{cluster_quality}</b>. Use the cluster profiles below to decide which segment is suitable for buying, monitoring, or budget control."
                        )

                        c1, c2 = st.columns(2)

                        with c1:
                            scatter_df = pd.DataFrame(
                                {
                                    "PCA 1": result["pca_x"],
                                    "PCA 2": result["pca_y"],
                                    "Cluster": [f"Cluster {x}" for x in result["labels"]],
                                }
                            )
                            fig = px.scatter(scatter_df, x="PCA 1", y="PCA 2", color="Cluster", title="Cluster Visualization - PCA 2D", opacity=0.7)
                            fig.update_layout(height=430)
                            st.plotly_chart(fig, use_container_width=True)
                            st.caption("PCA reduces selected features into two dimensions for visualization only.")

                        with c2:
                            elbow = result["elbow"]
                            fig = make_subplots(specs=[[{"secondary_y": True}]])
                            fig.add_trace(go.Scatter(x=elbow["k_values"], y=elbow["inertias"], name="Inertia"), secondary_y=False)
                            fig.add_trace(go.Scatter(x=elbow["k_values"], y=elbow["silhouettes"], name="Silhouette"), secondary_y=True)
                            fig.update_layout(title=f"Elbow Method - Suggested K: {elbow['best_k']}", xaxis_title="K", height=430)
                            st.plotly_chart(fig, use_container_width=True)
                            st.caption("Lower inertia and higher silhouette are generally preferred when choosing K.")

                        st.markdown("**Cluster Profile Interpretation**")
                        cluster_profile = build_cluster_interpretation(result["cluster_stats"])
                        if not cluster_profile.empty:
                            st.dataframe(cluster_profile, use_container_width=True)

                        st.markdown("**Average Statistics by Cluster**")
                        st.dataframe(result["cluster_stats"], use_container_width=True)

                        df_out = df_filtered.copy().reset_index(drop=True)
                        df_out["Cluster"] = result["labels"]
                        csv_out = df_out.to_csv(index=False).encode("utf-8")
                        st.download_button("Download Clustering Result", csv_out, "hasil_clustering.csv", "text/csv")

                        with st.expander("Features used by the model"):
                            st.write(result["features_used"])

                    except Exception as e:
                        st.error(f"Error: {e}")
