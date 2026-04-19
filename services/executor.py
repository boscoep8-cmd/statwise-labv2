"""
executor.py
-----------
Sandboxed Python code execution engine.

This replaces the old STAT_REGISTRY routing approach.
The LLM writes Python code; we run it in a restricted subprocess
with a read-only view of the dataframe and a curated set of
scientific libraries. No internet, no file writes, no os access.

The execution environment provides:
  - df           : the cleaned pandas DataFrame
  - pd, np       : pandas and numpy
  - scipy.stats  : statistical tests
  - statsmodels  : regression models
  - result       : dict the code should populate with its findings

Security model:
  - subprocess with a 60-second timeout
  - no __import__ of os, sys, subprocess, socket, etc.
  - restricted builtins (no open, exec, eval, __import__)
  - stdout/stderr captured and returned for debugging

Chart generation:
  - code may set result["_charts"] = [{"type": str, "title": str, "b64": str}]
  - matplotlib is available but output must be captured to base64
"""
from __future__ import annotations

import io
import sys
import json
import base64
import textwrap
import traceback
import multiprocessing
from typing import Optional

import numpy as np
import pandas as pd


# ── Allowed imports the sandbox exposes ──────────────────────────────────────

SANDBOX_IMPORTS = """
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    chi2_contingency, fisher_exact, ttest_ind, mannwhitneyu,
    f_oneway, pearsonr, spearmanr, shapiro, levene, kruskal,
    wilcoxon, norm, t as t_dist, chi2 as chi2_dist,
    pointbiserialr, kendalltau, zscore, iqr,
    kaplan_meier_estimator,
)
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.diagnostic import het_breuschpagan
from lifelines import KaplanMeierFitter, CoxPHFitter
import pingouin as pg

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64

def _fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64
"""

FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib",
    "pickle", "shelve", "tempfile", "glob", "ftplib", "smtplib",
    "http", "urllib", "requests", "httpx", "aiohttp",
    "builtins", "importlib", "ctypes", "cffi",
}

RESULT_SCHEMA = """
# result dict MUST contain at minimum:
# result = {
#   "test_name": str,           # human-readable name of the analysis
#   "statistic": float|None,    # main test statistic
#   "p_value": float|None,      # p-value (0.0–1.0)
#   "effect_size": float|None,  # effect size measure
#   "effect_size_label": str,   # e.g. "Cohen's d", "Cramér's V"
#   "confidence_interval": [lo, hi] | None,
#   "degrees_of_freedom": int|None,
#   "sample_size": int,
#   "additional": dict,         # any extra tables, ORs, regression coefficients, etc.
#   "warnings": [str],          # assumption violations or data issues
#   "code_used": str,           # brief description of what was run
#   "_charts": [                # optional — matplotlib charts as base64
#     {"type": str, "title": str, "b64": _fig_to_b64(fig)}
#   ]
# }
"""


def _run_in_subprocess(code: str, df_json: str, result_queue: multiprocessing.Queue) -> None:
    """Worker function — runs in a separate process."""
    try:
        # Deserialise dataframe
        df = pd.read_json(io.StringIO(df_json), orient="split")

        # Build execution namespace
        namespace: dict = {"df": df, "result": {}, "_charts": []}

        # Inject allowed imports
        exec(compile(SANDBOX_IMPORTS, "<imports>", "exec"), namespace)  # noqa: S102

        # Block dangerous builtins
        safe_builtins = {
            k: v for k, v in __builtins__.items()  # type: ignore[attr-defined]
            if k not in ("open", "exec", "eval", "compile", "__import__",
                         "input", "breakpoint")
        } if isinstance(__builtins__, dict) else {}

        namespace["__builtins__"] = safe_builtins

        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()

        try:
            exec(compile(code, "<analysis>", "exec"), namespace)  # noqa: S102
        finally:
            captured_stdout = sys.stdout.getvalue()
            sys.stdout = old_stdout

        result = namespace.get("result", {})

        # Validate p-value if present
        p = result.get("p_value")
        if p is not None:
            try:
                pf = float(p)
                if not (0.0 <= pf <= 1.0):
                    result["warnings"] = result.get("warnings", []) + [
                        f"p-value {pf:.4f} is outside [0,1] — check analysis."
                    ]
            except (TypeError, ValueError):
                pass

        result["_stdout"] = captured_stdout[:2000]  # cap stdout
        result_queue.put({"ok": True, "result": result})

    except Exception:
        tb = traceback.format_exc()
        result_queue.put({"ok": False, "error": tb})


def execute_code(code: str, df: pd.DataFrame, timeout: int = 60) -> dict:
    """
    Execute analysis code in a sandboxed subprocess.

    Returns:
      {
        "ok": bool,
        "result": dict,     # populated by the code
        "error": str,       # present only if ok=False
        "stdout": str,      # captured print output
      }
    """
    # Serialise dataframe
    df_json = df.to_json(orient="split", date_format="iso")

    # Validate no forbidden imports in code
    for mod in FORBIDDEN_MODULES:
        if f"import {mod}" in code or f"from {mod}" in code:
            return {
                "ok": False,
                "error": f"Security: import of '{mod}' is not allowed in analysis code.",
                "result": {},
                "stdout": "",
            }

    q: multiprocessing.Queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_run_in_subprocess, args=(code, df_json, q))
    p.start()
    p.join(timeout=timeout)

    if p.is_alive():
        p.terminate()
        p.join()
        return {
            "ok": False,
            "error": f"Analysis timed out after {timeout} seconds.",
            "result": {},
            "stdout": "",
        }

    if q.empty():
        return {
            "ok": False,
            "error": "Analysis subprocess exited without returning a result.",
            "result": {},
            "stdout": "",
        }

    outcome = q.get()
    if outcome["ok"]:
        r = outcome["result"]
        stdout = r.pop("_stdout", "")
        return {"ok": True, "result": r, "stdout": stdout, "error": ""}
    else:
        return {"ok": False, "error": outcome["error"], "result": {}, "stdout": ""}


def build_execution_prompt_suffix() -> str:
    """Returns the schema comment to append to code-generation prompts."""
    return RESULT_SCHEMA
