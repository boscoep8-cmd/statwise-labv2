"""
ingest.py
---------
Dataset loading, cleaning, and schema detection.

The cleaning pipeline runs BEFORE any analysis and logs every action
so the researcher knows exactly what was changed and why.

Pipeline:
  load → basic_clean → build_schema → detect_types (LLM) → quality_warnings (LLM)
"""
from __future__ import annotations

import os
import json
import numpy as np
import pandas as pd
import pyreadstat
from typing import Optional


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_dataframe(file_path: str) -> pd.DataFrame:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    elif ext == ".sav":
        df, _ = pyreadstat.read_sav(file_path)
        return df
    elif ext == ".dta":
        return pd.read_stata(file_path)
    raise ValueError(f"Unsupported file format: {ext}")


# ── Cleaning ──────────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply a conservative set of cleaning steps.
    Returns (cleaned_df, log_of_actions).

    Conservative = we log and warn but we don't silently drop rows with missing
    values — that's left to the stat functions which call .dropna() per analysis.
    """
    log: list[str] = []
    original_shape = df.shape

    # 1. Strip whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    # 2. Drop columns that are entirely null
    null_cols = [c for c in df.columns if df[c].isna().all()]
    if null_cols:
        df = df.drop(columns=null_cols)
        log.append(f"Removed {len(null_cols)} fully-empty column(s): {null_cols}")

    # 3. Drop completely duplicate rows
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates()
        log.append(f"Removed {n_dupes} fully-duplicate row(s)")

    # 4. Coerce object columns to numeric where >80% of values parse successfully
    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        pct_valid = converted.notna().sum() / max(len(df), 1)
        if pct_valid > 0.80 and converted.notna().sum() > 0:
            df[col] = converted
            log.append(f"Converted '{col}' from text to numeric (>80% parseable)")

    # 5. Strip whitespace from remaining string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # 6. Standardise common boolean representations (yes/no, 1/0, true/false)
    bool_map = {
        "yes": 1, "no": 0, "true": 1, "false": 0,
        "positive": 1, "negative": 0,
        "Yes": 1, "No": 0, "True": 1, "False": 0,
        "YES": 1, "NO": 0, "TRUE": 1, "FALSE": 0,
        "Positive": 1, "Negative": 0, "POSITIVE": 1, "NEGATIVE": 0,
    }
    for col in df.select_dtypes(include="object").columns:
        if df[col].nunique() <= 4:  # only try on low-cardinality columns
            mapped = df[col].map(bool_map)
            if mapped.notna().sum() / max(len(df), 1) > 0.9:
                df[col] = mapped
                log.append(f"Standardised '{col}' boolean values to 0/1")

    if not log:
        log.append("No cleaning actions needed — dataset looks clean.")

    return df, log


# ── Schema building ────────────────────────────────────────────────────────────

def build_schema(df: pd.DataFrame) -> dict:
    """Build a per-column schema dict for LLM prompts."""
    schema = {}
    for col in df.columns:
        s = df[col]
        n_unique = int(s.nunique())
        n_missing = int(s.isna().sum())
        entry: dict = {
            "dtype": str(s.dtype),
            "n_unique": n_unique,
            "n_missing": n_missing,
            "missing_pct": round(n_missing / max(len(df), 1) * 100, 1),
        }
        if n_unique <= 12:
            entry["unique_values"] = sorted(
                [str(v) for v in s.dropna().unique()]
            )
        if pd.api.types.is_numeric_dtype(s) and not s.empty:
            entry["min"] = round(float(s.min()), 4)
            entry["max"] = round(float(s.max()), 4)
            entry["mean"] = round(float(s.mean()), 4)
        schema[col] = entry
    return schema


def build_basic_column_types(df: pd.DataFrame) -> dict:
    """
    Pandas-only column type detection as a fast fallback.
    Used while the LLM schema detection runs, and as a fallback if it fails.
    """
    types = {}
    for col in df.columns:
        s = df[col]
        n_unique = int(s.nunique())
        total = len(s)
        if pd.api.types.is_numeric_dtype(s):
            if n_unique == 2:
                col_type = "binary"
            elif n_unique <= 10:
                col_type = "categorical"
            else:
                col_type = "continuous"
        elif pd.api.types.is_bool_dtype(s):
            col_type = "binary"
        elif n_unique <= 10 and total > 0:
            col_type = "categorical"
        elif n_unique <= 50 and total > 0:
            col_type = "ordinal"
        else:
            col_type = "text"
        types[col] = {
            "type": col_type,
            "label": col.replace("_", " ").title(),
            "suggested_role": "predictor",
        }
    return types


def build_sample_stats(df: pd.DataFrame, schema: dict) -> dict:
    """Summary stats for the quality-check prompt."""
    return {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "missing_summary": {
            c: schema[c]["missing_pct"]
            for c in schema
            if schema[c]["missing_pct"] > 0
        },
        "high_cardinality_cols": [
            c for c in schema if schema[c]["n_unique"] > len(df) * 0.9
        ],
    }
