"""
stat_functions.py
-----------------
Pre-written, deterministic statistical functions.
The LLM decides WHICH to call and WHY.
Python does the actual computation — no hallucinated numbers.

Each function returns a StatResult dataclass with a .to_dict() method
so results can be serialised to JSON and sent to the frontend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StatResult:
    test_name: str
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    effect_size: Optional[float] = None
    effect_size_label: str = ""
    confidence_interval: Optional[tuple[float, float]] = None
    degrees_of_freedom: Optional[int] = None
    sample_size: Optional[int] = None
    additional: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    assumptions_met: bool = True
    code_used: str = ""

    def to_dict(self) -> dict:
        return {
            "test_name": self.test_name,
            "statistic": round(self.statistic, 4) if self.statistic is not None else None,
            "p_value": round(self.p_value, 4) if self.p_value is not None else None,
            "effect_size": round(self.effect_size, 4) if self.effect_size is not None else None,
            "effect_size_label": self.effect_size_label,
            "confidence_interval": [round(v, 4) for v in self.confidence_interval] if self.confidence_interval else None,
            "degrees_of_freedom": self.degrees_of_freedom,
            "sample_size": self.sample_size,
            "additional": self.additional,
            "warnings": self.warnings,
            "assumptions_met": self.assumptions_met,
            "code_used": self.code_used,
        }


# ── CATEGORICAL ↔ CATEGORICAL ──────────────────────────────────────────────────

def chi_square_test(df: pd.DataFrame, col1: str, col2: str) -> StatResult:
    """Chi-square test of independence for two categorical variables."""
    table = pd.crosstab(df[col1], df[col2])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = int(table.values.sum())
    cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))

    additional: dict[str, Any] = {"contingency_table": table.to_dict()}
    if table.shape == (2, 2):
        a, b, c, d = (
            table.values[0, 0], table.values[0, 1],
            table.values[1, 0], table.values[1, 1],
        )
        or_val = (a * d) / (b * c) if (b * c) > 0 else None
        if or_val:
            se = float(np.sqrt(1/a + 1/b + 1/c + 1/d))
            ci = (float(np.exp(np.log(or_val) - 1.96 * se)),
                  float(np.exp(np.log(or_val) + 1.96 * se)))
            additional["odds_ratio"] = round(or_val, 4)
            additional["odds_ratio_ci_95"] = [round(v, 4) for v in ci]

    warnings = []
    if (expected < 5).any():
        warnings.append("Some expected cell frequencies < 5. Consider Fisher's exact test.")

    return StatResult(
        test_name="Chi-Square Test of Independence",
        statistic=float(chi2), p_value=float(p),
        effect_size=cramers_v, effect_size_label="Cramér's V",
        degrees_of_freedom=int(dof), sample_size=n,
        additional=additional, warnings=warnings,
        assumptions_met=len(warnings) == 0,
        code_used=f"chi2_contingency(pd.crosstab(df['{col1}'], df['{col2}']))",
    )


def fishers_exact(df: pd.DataFrame, col1: str, col2: str) -> StatResult:
    """Fisher's exact test — for 2×2 tables with small expected frequencies."""
    table = pd.crosstab(df[col1], df[col2])
    if table.shape != (2, 2):
        raise ValueError("Fisher's exact test requires a 2×2 table.")
    or_val, p = stats.fisher_exact(table.values)
    return StatResult(
        test_name="Fisher's Exact Test",
        statistic=float(or_val), p_value=float(p),
        effect_size=float(or_val), effect_size_label="Odds Ratio",
        sample_size=int(table.values.sum()),
        code_used=f"fisher_exact(pd.crosstab(df['{col1}'], df['{col2}']))",
    )


# ── CONTINUOUS ↔ GROUPS ────────────────────────────────────────────────────────

def independent_t_test(df: pd.DataFrame, value_col: str, group_col: str) -> StatResult:
    """Independent samples t-test comparing means of exactly 2 groups."""
    groups = df[group_col].dropna().unique()
    if len(groups) != 2:
        raise ValueError(f"t-test requires exactly 2 groups, found {len(groups)}.")
    g1 = df[df[group_col] == groups[0]][value_col].dropna()
    g2 = df[df[group_col] == groups[1]][value_col].dropna()
    _, lev_p = stats.levene(g1, g2)
    equal_var = lev_p > 0.05
    t, p = stats.ttest_ind(g1, g2, equal_var=equal_var)
    n1, n2 = len(g1), len(g2)
    pooled = float(np.sqrt(((n1-1)*g1.std()**2 + (n2-1)*g2.std()**2) / (n1+n2-2)))
    d = float((g1.mean() - g2.mean()) / pooled) if pooled > 0 else 0.0

    warnings = []
    if not equal_var:
        warnings.append("Unequal variances (Levene p<.05) — Welch's correction applied.")

    return StatResult(
        test_name="Independent t-Test" if equal_var else "Welch's t-Test",
        statistic=float(t), p_value=float(p),
        effect_size=d, effect_size_label="Cohen's d",
        degrees_of_freedom=int(n1+n2-2), sample_size=int(n1+n2),
        additional={
            f"mean_{groups[0]}": round(float(g1.mean()), 4),
            f"mean_{groups[1]}": round(float(g2.mean()), 4),
            f"sd_{groups[0]}": round(float(g1.std()), 4),
            f"sd_{groups[1]}": round(float(g2.std()), 4),
            "equal_variances": equal_var,
        },
        warnings=warnings,
        code_used=f"ttest_ind(df[df['{group_col}']=='{groups[0]}']['{value_col}'], ...)",
    )


def mann_whitney_u(df: pd.DataFrame, value_col: str, group_col: str) -> StatResult:
    """Mann-Whitney U — non-parametric alternative to t-test."""
    groups = df[group_col].dropna().unique()
    if len(groups) != 2:
        raise ValueError(f"Mann-Whitney requires exactly 2 groups, found {len(groups)}.")
    g1 = df[df[group_col] == groups[0]][value_col].dropna()
    g2 = df[df[group_col] == groups[1]][value_col].dropna()
    u, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
    n1, n2 = len(g1), len(g2)
    r = float(1 - (2 * u) / (n1 * n2))
    return StatResult(
        test_name="Mann-Whitney U Test",
        statistic=float(u), p_value=float(p),
        effect_size=r, effect_size_label="Rank-biserial r",
        sample_size=int(n1+n2),
        code_used="mannwhitneyu(g1, g2, alternative='two-sided')",
    )


def one_way_anova(df: pd.DataFrame, value_col: str, group_col: str) -> StatResult:
    """One-way ANOVA for comparing means across 3+ groups."""
    grps = [g[value_col].dropna().values for _, g in df.groupby(group_col)]
    f, p = stats.f_oneway(*grps)
    n = int(sum(len(g) for g in grps))
    k = len(grps)
    grand = float(df[value_col].mean())
    ss_b = float(sum(len(g) * (np.mean(g) - grand)**2 for g in grps))
    ss_t = float(sum((v - grand)**2 for v in df[value_col].dropna()))
    eta_sq = float(ss_b / ss_t) if ss_t > 0 else 0.0
    return StatResult(
        test_name="One-Way ANOVA",
        statistic=float(f), p_value=float(p),
        effect_size=eta_sq, effect_size_label="η² (eta-squared)",
        degrees_of_freedom=k-1, sample_size=n,
        additional={"n_groups": k},
        code_used=f"f_oneway(*[g['{value_col}'].dropna() for _, g in df.groupby('{group_col}')])",
    )


# ── CONTINUOUS ↔ CONTINUOUS ────────────────────────────────────────────────────

def pearson_correlation(df: pd.DataFrame, col1: str, col2: str) -> StatResult:
    """Pearson correlation for two continuous normally-distributed variables."""
    clean = df[[col1, col2]].dropna()
    r, p = stats.pearsonr(clean[col1], clean[col2])
    n = len(clean)
    z = float(np.arctanh(r))
    se = float(1 / np.sqrt(n - 3))
    ci = (float(np.tanh(z - 1.96*se)), float(np.tanh(z + 1.96*se)))

    warnings = []
    if n < 50:
        _, p1 = stats.shapiro(clean[col1])
        _, p2 = stats.shapiro(clean[col2])
        if p1 < 0.05 or p2 < 0.05:
            warnings.append("Non-normality detected. Consider Spearman correlation.")

    return StatResult(
        test_name="Pearson Correlation",
        statistic=float(r), p_value=float(p),
        effect_size=float(r**2), effect_size_label="R²",
        confidence_interval=ci, sample_size=n,
        additional={"r_squared": round(float(r**2), 4)},
        warnings=warnings,
        code_used=f"pearsonr(df['{col1}'], df['{col2}'])",
    )


def spearman_correlation(df: pd.DataFrame, col1: str, col2: str) -> StatResult:
    """Spearman rank correlation — non-parametric."""
    clean = df[[col1, col2]].dropna()
    rho, p = stats.spearmanr(clean[col1], clean[col2])
    return StatResult(
        test_name="Spearman Rank Correlation",
        statistic=float(rho), p_value=float(p),
        effect_size=float(rho**2), effect_size_label="ρ²",
        sample_size=len(clean),
        code_used=f"spearmanr(df['{col1}'], df['{col2}'])",
    )


# ── REGRESSION ─────────────────────────────────────────────────────────────────

def logistic_regression(df: pd.DataFrame, dependent: str, predictors: list[str]) -> StatResult:
    """Binary logistic regression — returns ORs with CIs."""
    clean = df[[dependent] + predictors].dropna()
    X = sm.add_constant(clean[predictors])
    model = sm.Logit(clean[dependent], X).fit(disp=0)
    ors = {k: round(float(v), 4) for k, v in np.exp(model.params).items()}
    ci = np.exp(model.conf_int())
    return StatResult(
        test_name="Binary Logistic Regression",
        statistic=float(model.llf), p_value=float(model.llr_pvalue),
        effect_size=float(model.prsquared), effect_size_label="McFadden R²",
        sample_size=int(len(clean)),
        additional={
            "odds_ratios": ors,
            "ci_lower": {k: round(float(v), 4) for k, v in ci[0].items()},
            "ci_upper": {k: round(float(v), 4) for k, v in ci[1].items()},
            "aic": round(float(model.aic), 2),
        },
        code_used=f"sm.Logit(df['{dependent}'], sm.add_constant(df[{predictors}])).fit()",
    )


def linear_regression(df: pd.DataFrame, dependent: str, predictors: list[str]) -> StatResult:
    """Multiple linear regression (OLS)."""
    clean = df[[dependent] + predictors].dropna()
    X = sm.add_constant(clean[predictors])
    model = sm.OLS(clean[dependent], X).fit()
    return StatResult(
        test_name="Linear Regression (OLS)",
        statistic=float(model.fvalue), p_value=float(model.f_pvalue),
        effect_size=float(model.rsquared_adj), effect_size_label="Adjusted R²",
        sample_size=int(len(clean)),
        additional={
            "r_squared": round(float(model.rsquared), 4),
            "coefficients": {k: round(float(v), 4) for k, v in model.params.items()},
            "p_values": {k: round(float(v), 4) for k, v in model.pvalues.items()},
            "aic": round(float(model.aic), 2),
        },
        code_used=f"sm.OLS(df['{dependent}'], sm.add_constant(df[{predictors}])).fit()",
    )


# ── PUBLIC HEALTH ──────────────────────────────────────────────────────────────

def relative_risk(df: pd.DataFrame, exposure_col: str, outcome_col: str) -> StatResult:
    """Relative Risk (Risk Ratio) for cohort/cross-sectional studies."""
    table = pd.crosstab(df[exposure_col], df[outcome_col])
    if table.shape != (2, 2):
        raise ValueError("Relative risk requires a 2×2 table.")
    a, b = int(table.iloc[1, 1]), int(table.iloc[1, 0])
    c, d = int(table.iloc[0, 1]), int(table.iloc[0, 0])
    r1 = a / (a + b) if (a + b) > 0 else 0
    r0 = c / (c + d) if (c + d) > 0 else 0
    rr = r1 / r0 if r0 > 0 else float("inf")
    se = float(np.sqrt(b/(a*(a+b)) + d/(c*(c+d))))
    ci = (float(np.exp(np.log(rr) - 1.96*se)), float(np.exp(np.log(rr) + 1.96*se)))
    return StatResult(
        test_name="Relative Risk (Risk Ratio)",
        statistic=float(rr), p_value=None,
        effect_size=float(rr), effect_size_label="RR",
        confidence_interval=ci, sample_size=int(table.values.sum()),
        additional={"risk_exposed": round(r1, 4), "risk_unexposed": round(r0, 4)},
        code_used=f"Calculated from pd.crosstab(df['{exposure_col}'], df['{outcome_col}'])",
    )


def descriptive_stats(df: pd.DataFrame, cols: list[str] | None = None) -> dict:
    """Full descriptive statistics for numeric columns."""
    subset = df[cols] if cols else df
    numeric = subset.select_dtypes(include=[np.number])
    result = {}
    for col in numeric.columns:
        s = numeric[col].dropna()
        result[col] = {
            "n": int(len(s)),
            "missing": int(df[col].isna().sum()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
            "skewness": round(float(s.skew()), 4),
            "kurtosis": round(float(s.kurtosis()), 4),
        }
    return result


# ── REGISTRY ───────────────────────────────────────────────────────────────────

STAT_REGISTRY: dict[str, Any] = {
    "chi_square_test": chi_square_test,
    "fishers_exact": fishers_exact,
    "independent_t_test": independent_t_test,
    "mann_whitney_u": mann_whitney_u,
    "one_way_anova": one_way_anova,
    "pearson_correlation": pearson_correlation,
    "spearman_correlation": spearman_correlation,
    "logistic_regression": logistic_regression,
    "linear_regression": linear_regression,
    "relative_risk": relative_risk,
    "descriptive_stats": descriptive_stats,
}
