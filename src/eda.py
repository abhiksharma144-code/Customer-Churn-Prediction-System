"""Exploratory Data Analysis (EDA) metric helpers and Plotly chart builders."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import (
    COLORS,
    TARGET_COLUMN,
    TENURE_LABELS,
    apply_plotly_theme,
)


def compute_kpis(df: pd.DataFrame) -> dict:
    """Calculate dynamic overview KPIs from the current (possibly filtered) DataFrame."""
    total = int(len(df))
    if total == 0:
        return {
            "total_customers": 0,
            "churned": 0,
            "retained": 0,
            "churn_rate": 0.0,
            "avg_monthly_charges": 0.0,
        }

    churned = int((df[TARGET_COLUMN] == "Yes").sum())
    retained = total - churned
    churn_rate = (churned / total) * 100.0
    avg_monthly = float(pd.to_numeric(df["MonthlyCharges"], errors="coerce").mean())

    return {
        "total_customers": total,
        "churned": churned,
        "retained": retained,
        "churn_rate": churn_rate,
        "avg_monthly_charges": avg_monthly if pd.notna(avg_monthly) else 0.0,
    }


def churn_rate_by_category(
    df: pd.DataFrame,
    column: str,
    category_order: list[str] | None = None,
) -> pd.DataFrame:
    """Return customer count, churned count, and observed churn rate (%) per category."""
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=[column, "customers", "churned", "churn_rate"])

    temp = df[[column, TARGET_COLUMN]].copy()
    temp["is_churn"] = (temp[TARGET_COLUMN] == "Yes").astype(int)

    grouped = (
        temp.groupby(column, dropna=False, observed=False)
        .agg(
            customers=(TARGET_COLUMN, "count"),
            churned=("is_churn", "sum"),
        )
        .reset_index()
    )
    grouped["churn_rate"] = (grouped["churned"] / grouped["customers"]) * 100.0

    if category_order:
        grouped[column] = pd.Categorical(grouped[column], categories=category_order, ordered=True)
        grouped = grouped.sort_values(column).reset_index(drop=True)
        grouped[column] = grouped[column].astype(str)
    else:
        grouped = grouped.sort_values("churn_rate", ascending=False).reset_index(drop=True)

    return grouped


def generate_overview_summary(df: pd.DataFrame) -> list[str]:
    """Generate plain-language, data-driven bullet points for the Overview page."""
    kpis = compute_kpis(df)
    if kpis["total_customers"] == 0:
        return ["No customers match the current filter selection. Try widening your filters."]

    lines = [
        f"The current view contains **{kpis['total_customers']:,}** customers.",
        f"The observed churn rate is **{kpis['churn_rate']:.1f}%** ({kpis['churned']:,} churned, {kpis['retained']:,} retained).",
        f"Average monthly charges are **\${kpis['avg_monthly_charges']:.2f}**.",
    ]

    # Identify the highest observed churn segment among core business dimensions
    best_segment = None
    for col, label in [
        ("Contract", "contract type"),
        ("TenureGroup", "tenure group"),
        ("InternetService", "internet service"),
        ("PaymentMethod", "payment method"),
    ]:
        if col not in df.columns:
            continue
        tbl = churn_rate_by_category(df, col)
        tbl = tbl[tbl["customers"] >= 20]  # avoid tiny noisy groups
        if tbl.empty:
            continue
        top = tbl.sort_values("churn_rate", ascending=False).iloc[0]
        if best_segment is None or top["churn_rate"] > best_segment[2]:
            best_segment = (label, str(top[col]), float(top["churn_rate"]), int(top["customers"]))

    if best_segment:
        dim_label, seg_name, rate, count = best_segment
        lines.append(
            f"The highest observed churn segment in the current filters is **{seg_name}** "
            f"({dim_label}): **{rate:.1f}%** across {count:,} customers."
        )

    return lines


def generate_insights(df: pd.DataFrame) -> list[dict]:
    """Compute careful, data-supported observations across contract, tenure, and payment."""
    insights = []
    if df.empty:
        return insights

    overall_rate = (df[TARGET_COLUMN] == "Yes").mean() * 100.0

    for col, title, idea in [
        (
            "Contract",
            "Contract Length",
            "Suggestion: Offer transparent plan comparisons and clear optional incentives for longer-term commitments, without locking customers into unclear terms.",
        ),
        (
            "TenureGroup",
            "Customer Tenure",
            "Suggestion: Prioritize early onboarding check-ins and proactive support for newer customers during their first 12 months.",
        ),
        (
            "PaymentMethod",
            "Payment Method",
            "Suggestion: Make automatic payment options easy to discover and highlight billing reminders to reduce friction.",
        ),
        (
            "InternetService",
            "Internet Service Type",
            "Suggestion: Review service reliability, speed expectations, and perceived price-to-value for plans showing higher observed churn.",
        ),
    ]:
        if col not in df.columns:
            continue
        order = TENURE_LABELS if col == "TenureGroup" else None
        tbl = churn_rate_by_category(df, col, category_order=order)
        if tbl.empty:
            continue
        top = tbl.sort_values("churn_rate", ascending=False).iloc[0]
        low = tbl.sort_values("churn_rate", ascending=True).iloc[0]
        diff = float(top["churn_rate"] - overall_rate)
        insights.append(
            {
                "category": title,
                "headline": f"'{top[col]}' shows the highest observed churn rate at {top['churn_rate']:.1f}%",
                "detail": (
                    f"Across {int(top['customers']):,} customers in '{top[col]}', observed churn is "
                    f"{top['churn_rate']:.1f}% ({diff:+.1f} percentage points vs. the overall {overall_rate:.1f}% rate). "
                    f"By comparison, '{low[col]}' has an observed churn rate of {low['churn_rate']:.1f}% "
                    f"({int(low['customers']):,} customers)."
                ),
                "suggestion": idea,
            }
        )

    return insights


# --- Interactive Plotly Chart Builders ---

def chart_churn_count(df: pd.DataFrame) -> go.Figure:
    """Bar chart of churn vs. retained customer counts."""
    counts = (
        df[TARGET_COLUMN]
        .value_counts()
        .reindex(["No", "Yes"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Churn", "Count"]
    counts["Label"] = counts["Churn"].map({"No": "Retained (No)", "Yes": "Churned (Yes)"})
    counts["Pct"] = counts["Count"] / max(counts["Count"].sum(), 1) * 100.0
    counts["Text"] = counts.apply(lambda r: f"{int(r['Count']):,} ({r['Pct']:.1f}%)", axis=1)

    fig = px.bar(
        counts,
        x="Label",
        y="Count",
        color="Churn",
        text="Text",
        color_discrete_map={"No": "#334155", "Yes": COLORS["churn_yes"]},
    )
    fig.update_traces(textposition="outside", cliponaxis=False, width=0.52)
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
    return apply_plotly_theme(fig, title="Churn vs. Retained Customers")


def chart_churn_rate_bar(
    df: pd.DataFrame,
    column: str,
    title: str,
    x_label: str,
    category_order: list[str] | None = None,
    horizontal: bool = False,
) -> go.Figure:
    """Bar chart displaying observed churn rate (%) for any categorical feature."""
    tbl = churn_rate_by_category(df, column, category_order=category_order)
    tbl["Text"] = tbl["churn_rate"].map(lambda v: f"{v:.1f}%")

    if horizontal:
        tbl_plot = tbl.sort_values("churn_rate", ascending=True)
        fig = px.bar(
            tbl_plot,
            x="churn_rate",
            y=column,
            orientation="h",
            text="Text",
            custom_data=["customers", "churned"],
            color="churn_rate",
            color_continuous_scale=["#CBD5E1", "#64748B", "#B91C1C"],
        )
        fig.update_traces(
            textposition="outside",
            hovertemplate=(
                f"<b>%{{y}}</b><br>Churn Rate: %{{x:.1f}}%<br>"
                "Churned: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
            ),
        )
        fig.update_layout(
            coloraxis_showscale=False,
            xaxis_title="Observed Churn Rate (%)",
            yaxis_title="",
            xaxis_range=[0, max(float(tbl["churn_rate"].max()) * 1.25, 10) if not tbl.empty else 100],
        )
    else:
        fig = px.bar(
            tbl,
            x=column,
            y="churn_rate",
            text="Text",
            custom_data=["customers", "churned"],
            color="churn_rate",
            color_continuous_scale=["#CBD5E1", "#64748B", "#B91C1C"],
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                f"<b>%{{x}}</b><br>Churn Rate: %{{y:.1f}}%<br>"
                "Churned: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
            ),
        )
        fig.update_layout(
            coloraxis_showscale=False,
            xaxis_title=x_label,
            yaxis_title="Observed Churn Rate (%)",
            yaxis_range=[0, max(float(tbl["churn_rate"].max()) * 1.25, 10) if not tbl.empty else 100],
        )
    return apply_plotly_theme(fig, title=title)


def chart_distribution(
    df: pd.DataFrame,
    column: str,
    title: str,
    x_label: str,
    nbins: int = 30,
) -> go.Figure:
    """Histogram of a numeric column split by churn status."""
    fig = px.histogram(
        df,
        x=column,
        color=TARGET_COLUMN,
        nbins=nbins,
        barmode="overlay",
        opacity=0.62,
        color_discrete_map={"No": "#64748B", "Yes": COLORS["churn_yes"]},
        labels={TARGET_COLUMN: "Churn", column: x_label},
    )
    fig.update_layout(xaxis_title=x_label, yaxis_title="Customers")
    return apply_plotly_theme(fig, title=title)


def chart_monthly_charges_box(df: pd.DataFrame) -> go.Figure:
    """Box plot comparing MonthlyCharges across churned vs. retained customers."""
    plot_df = df.copy()
    plot_df["Status"] = plot_df[TARGET_COLUMN].map({"No": "Retained (No)", "Yes": "Churned (Yes)"})
    fig = px.box(
        plot_df,
        x="Status",
        y="MonthlyCharges",
        color=TARGET_COLUMN,
        color_discrete_map={"No": "#475569", "Yes": COLORS["churn_yes"]},
        points="outliers",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Monthly Charges ($)")
    return apply_plotly_theme(fig, title="Monthly Charges vs. Churn Status")


def chart_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap showing linear correlations among numeric features and ChurnFlag."""
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    num_df = df[[c for c in cols if c in df.columns]].copy()
    for c in num_df.columns:
        num_df[c] = pd.to_numeric(num_df[c], errors="coerce")
    if TARGET_COLUMN in df.columns:
        num_df["Churn (1=Yes)"] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})

    corr = num_df.corr(numeric_only=True)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#1E3A8A"], [0.5, "#F8FAFC"], [1.0, "#B91C1C"]],
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=12),
            hovertemplate="%{y} vs %{x}: r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(yaxis_autorange="reversed")
    return apply_plotly_theme(fig, title="Numeric Feature Correlation Heatmap", height=400)
