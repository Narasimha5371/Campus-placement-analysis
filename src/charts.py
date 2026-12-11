"""Reusable Plotly charts driven by DBMS analytical views and ML/SHAP metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_branch_placement_and_salary(df_branch: pd.DataFrame) -> go.Figure:
    """Dual-axis bar (Placement Rate %) and line (Avg Salary) chart from vw_branch_placement_summary."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df_branch["branch"],
            y=df_branch["placement_rate_pct"],
            name="Placement Rate (%)",
            marker_color="#2563EB",
            text=df_branch["placement_rate_pct"].map(lambda v: f"{v:.1f}%"),
            textposition="auto",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_branch["branch"],
            y=df_branch["avg_salary"],
            name="Avg Placed Salary",
            mode="lines+markers+text",
            line=dict(color="#10B981", width=3),
            marker=dict(size=9),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Branch-wise Placement Rate (%) vs. Average Salary",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
        height=390,
    )
    fig.update_yaxes(title_text="Placement Rate (%)", range=[0, 105], secondary_y=False)
    fig.update_yaxes(title_text="Avg Salary", secondary_y=True)
    return fig


def plot_cgpa_vs_salary(df_placed: pd.DataFrame) -> go.Figure:
    """Scatter plot of CGPA vs. Salary colored by Internship Count."""
    plot_df = df_placed.copy()
    plot_df["internship_count_str"] = plot_df["internship_count"].astype(str)
    fig = px.scatter(
        plot_df,
        x="cgpa",
        y="salary",
        color="internship_count_str",
        hover_data=["branch", "workex_flag"],
        title="CGPA vs. Placed Salary (Colored by Internship Count)",
        labels={"cgpa": "CGPA (0-10)", "salary": "Placed Salary", "internship_count_str": "Internships"},
        height=390,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_skill_salary_box(df_skill_salaries: pd.DataFrame) -> go.Figure:
    """Box plot of placed salary distribution across top technical skills."""
    fig = px.box(
        df_skill_salaries,
        x="skill_name",
        y="salary",
        color="skill_name",
        title="Salary Distribution Across Top Technical Skills",
        labels={"skill_name": "Technical Skill", "salary": "Placed Salary"},
        height=390,
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_internship_salary_box(df_placed: pd.DataFrame) -> go.Figure:
    """Box plot of placed salary distribution across internship tiers."""
    plot_df = df_placed.copy()
    plot_df["internship_tier"] = plot_df["internship_count"].apply(
        lambda x: "3+" if int(x) >= 3 else str(int(x))
    )
    order = ["0", "1", "2", "3+"]
    fig = px.box(
        plot_df,
        x="internship_tier",
        y="salary",
        color="internship_tier",
        category_orders={"internship_tier": order},
        title="Salary Distribution Across Internship Tiers",
        labels={"internship_tier": "Internship Count", "salary": "Placed Salary"},
        height=390,
    )
    fig.update_layout(showlegend=False, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_correlation_heatmap(df_numeric: pd.DataFrame) -> go.Figure:
    """Correlation heatmap for numeric academic & experience features."""
    corr = df_numeric.corr(numeric_only=True).round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numeric Feature Correlation Heatmap",
        height=400,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_global_shap(global_shap: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of Global SHAP Feature Importance."""
    if not global_shap:
        return go.Figure()
    df = pd.DataFrame(global_shap[:12]).iloc[::-1]
    fig = px.bar(
        df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Global SHAP Feature Importance (Placement Drivers)",
        labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature"},
        color="mean_abs_shap",
        color_continuous_scale="Blues",
        height=400,
    )
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_local_shap(pos_shap: list[dict[str, Any]], neg_shap: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart showing positive vs negative local SHAP feature contributions."""
    items = pos_shap + neg_shap
    if not items:
        return go.Figure()
    df = pd.DataFrame(items).sort_values("shap_value", ascending=True)
    colors = ["#10B981" if v >= 0 else "#EF4444" for v in df["shap_value"]]
    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["feature"],
            orientation="h",
            marker_color=colors,
            text=df["shap_value"].map(lambda v: f"{v:+.3f}"),
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Key Factors Behind This Prediction",
        xaxis_title="Impact on Placement Chances (Green = Helps, Red = Hurts)",
        yaxis_title="",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_confusion_matrix(cm: list[list[int]]) -> go.Figure:
    """Confusion matrix heatmap for the best classifier."""
    labels = ["Not Placed", "Placed"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Cross-Validated Confusion Matrix (Best Classifier)",
        labels={"x": "Predicted", "y": "Actual"},
        height=360,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_roc_curve(roc_data: dict[str, list[float]], auc_score: float | None = None) -> go.Figure:
    """ROC curve for the best classifier."""
    fpr = roc_data.get("fpr", [])
    tpr = roc_data.get("tpr", [])
    title = f"ROC Curve (AUC = {auc_score:.3f})" if auc_score is not None else "ROC Curve"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Best Classifier", line=dict(color="#2563EB", width=3)))
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=360,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_salary_actual_vs_pred(scatter_data: dict[str, list[float]]) -> go.Figure:
    """Actual vs Predicted Salary scatter plot for the best regressor."""
    actual = scatter_data.get("actual", [])
    pred = scatter_data.get("predicted", [])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=pred,
            mode="markers",
            name="Students",
            marker=dict(color="#10B981", size=7, opacity=0.75),
        )
    )
    if actual and pred:
        min_v = min(min(actual), min(pred))
        max_v = max(max(actual), max(pred))
        fig.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit",
                line=dict(color="#64748B", dash="dash"),
            )
        )
    fig.update_layout(
        title="Salary Regression: Actual vs. CV Predicted",
        xaxis_title="Actual Placed Salary",
        yaxis_title="Predicted Salary",
        height=360,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig
