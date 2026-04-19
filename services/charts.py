"""
charts.py
---------
Server-side chart generation with matplotlib.
Returns base64-encoded PNG strings for embedding directly in HTML.

v2 changes:
  - auto_chart_from_result() replaces auto_chart() to work with
    dynamic executor results rather than fixed STAT_REGISTRY params.
  - The executor can also generate charts directly in its code and
    put them in result["_charts"]. This file handles the fallback.
"""
from __future__ import annotations

import io
import base64
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Design tokens ─────────────────────────────────────────────────────────────
BLUE   = "#2563eb"
GREEN  = "#10b981"
AMBER  = "#f59e0b"
RED    = "#ef4444"
MUTED  = "#94a3b8"
INK    = "#0f172a"
BORDER = "#e2e8f0"
BG     = "#ffffff"
PALETTE = [BLUE, GREEN, AMBER, RED, "#8b5cf6", "#06b6d4"]


def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


def _style(fig: plt.Figure, ax: plt.Axes, title: str = "") -> None:
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    if title:
        ax.set_title(title, color=INK, fontsize=11, fontweight="bold", pad=10)


# ── Individual chart functions ─────────────────────────────────────────────────

def scatter(df: pd.DataFrame, x_col: str, y_col: str,
            hue_col: Optional[str] = None, title: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    clean = df[[x_col, y_col] + ([hue_col] if hue_col else [])].dropna()
    if hue_col:
        for i, grp in enumerate(clean[hue_col].unique()):
            sub = clean[clean[hue_col] == grp]
            ax.scatter(sub[x_col], sub[y_col], color=PALETTE[i % len(PALETTE)],
                       alpha=0.6, s=35, label=str(grp))
        ax.legend(frameon=False, fontsize=8, labelcolor=MUTED)
    else:
        ax.scatter(clean[x_col], clean[y_col], color=BLUE, alpha=0.6, s=35)
    try:
        m, b = np.polyfit(clean[x_col], clean[y_col], 1)
        x_line = np.linspace(clean[x_col].min(), clean[x_col].max(), 200)
        ax.plot(x_line, m * x_line + b, color=RED, linewidth=1.5, linestyle="--", alpha=0.7)
    except Exception:
        pass
    ax.set_xlabel(x_col, fontsize=9)
    ax.set_ylabel(y_col, fontsize=9)
    _style(fig, ax, title or f"{x_col} vs {y_col}")
    return _fig_to_b64(fig)


def histogram(df: pd.DataFrame, col: str, bins: int = 20, title: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    data = df[col].dropna()
    ax.hist(data, bins=bins, color=BLUE, alpha=0.75, edgecolor=BG)
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(data)
        x = np.linspace(data.min(), data.max(), 300)
        ax2 = ax.twinx()
        ax2.plot(x, kde(x), color=RED, linewidth=1.5, alpha=0.8)
        ax2.set_ylabel("Density", color=MUTED, fontsize=8)
        ax2.tick_params(colors=MUTED, labelsize=8)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(BORDER)
    except Exception:
        pass
    ax.set_xlabel(col, fontsize=9)
    ax.set_ylabel("Frequency", fontsize=9)
    _style(fig, ax, title or f"Distribution of {col}")
    return _fig_to_b64(fig)


def box_plot(df: pd.DataFrame, value_col: str, group_col: str, title: str = "") -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    groups = [df[df[group_col] == g][value_col].dropna() for g in df[group_col].unique()]
    labels = [str(g) for g in df[group_col].unique()]
    bp = ax.boxplot(
        groups, labels=labels, patch_artist=True,
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
        flierprops={"marker": "o", "color": MUTED, "markersize": 4, "alpha": 0.5},
    )
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
    ax.set_ylabel(value_col, fontsize=9)
    _style(fig, ax, title or f"{value_col} by {group_col}")
    return _fig_to_b64(fig)


def correlation_heatmap(df: pd.DataFrame, cols: Optional[list] = None, title: str = "") -> str:
    numeric = df[cols].select_dtypes(include=np.number) if cols else df.select_dtypes(include=np.number)
    corr = numeric.corr()
    size = max(5, len(corr) * 0.9)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, ax=ax, annot=True, fmt=".2f", cmap=cmap,
        center=0, square=True, linewidths=0.5,
        annot_kws={"size": 9, "color": INK},
        cbar_kws={"shrink": 0.8},
    )
    ax.tick_params(colors=MUTED, labelsize=9)
    _style(fig, ax, title or "Correlation Matrix")
    return _fig_to_b64(fig)


# ── Smart fallback chart from dynamic result ───────────────────────────────────

def auto_chart_from_result(
    df: pd.DataFrame,
    stat_result: dict,
    code_result: dict,
) -> list[dict]:
    """
    Produce fallback charts when the executor code didn't generate its own.
    Uses the stat_result and the test_name to decide what to draw.
    Charts are optional — never crashes the analysis pipeline.
    """
    charts = []
    try:
        test_name = (stat_result.get("test_name") or "").lower()
        additional = stat_result.get("additional") or {}

        # Correlation / scatter
        if any(k in test_name for k in ("correlation", "pearson", "spearman")):
            # Try to find the two columns from additional or code hint
            cols = _find_two_numeric_cols(df, additional, code_result)
            if cols:
                charts.append({
                    "type": "scatter",
                    "title": f"{cols[0]} vs {cols[1]}",
                    "b64": scatter(df, cols[0], cols[1]),
                })

        # Group comparisons: t-test, ANOVA, Mann-Whitney
        elif any(k in test_name for k in ("t-test", "anova", "mann-whitney", "kruskal")):
            value_col, group_col = _find_value_and_group(df, additional, code_result)
            if value_col and group_col:
                charts.append({
                    "type": "box",
                    "title": f"{value_col} by {group_col}",
                    "b64": box_plot(df, value_col, group_col),
                })

        # Descriptive stats → histogram of first numeric + heatmap
        elif "descriptive" in test_name:
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            if numeric_cols:
                charts.append({
                    "type": "histogram",
                    "title": f"Distribution of {numeric_cols[0]}",
                    "b64": histogram(df, numeric_cols[0]),
                })
            if len(numeric_cols) >= 2:
                charts.append({
                    "type": "heatmap",
                    "title": "Correlation Matrix",
                    "b64": correlation_heatmap(df),
                })

    except Exception:
        pass  # charts are always optional

    return charts


def _find_two_numeric_cols(df: pd.DataFrame, additional: dict, code_result: dict):
    """Heuristic: find two numeric column names from context."""
    # Check additional dict keys
    candidate_cols = [c for c in df.columns if c in str(additional) or c in str(code_result)]
    numeric = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) >= 2:
        return numeric[:2]
    # Fall back to first two numeric columns
    all_numeric = df.select_dtypes(include=np.number).columns.tolist()
    return all_numeric[:2] if len(all_numeric) >= 2 else None


def _find_value_and_group(df: pd.DataFrame, additional: dict, code_result: dict):
    """Heuristic: find value column and group column for box plots."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 10
    ]
    # Try to match from additional keys
    for key in additional:
        for col in df.columns:
            if col in key or key in col:
                if pd.api.types.is_numeric_dtype(df[col]) and col in numeric_cols:
                    group_candidates = [c for c in categorical_cols if c != col]
                    if group_candidates:
                        return col, group_candidates[0]
    if numeric_cols and categorical_cols:
        return numeric_cols[0], categorical_cols[0]
    return None, None


# ── Legacy compatibility (kept for any direct callers) ─────────────────────────

def auto_chart(df, fn_name, params, stat_result):
    """Legacy wrapper — used only if old code paths call it."""
    return auto_chart_from_result(df, stat_result, {"function_name": fn_name, **params})
