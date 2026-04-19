"""
llm.py
------
Direct Gemini REST calls — no SDK, no queuing, synchronous for the lab.

Key change from v1:
  The old decompose_question → recommend_test → STAT_REGISTRY routing is
  replaced by a single generate_analysis_code() call that writes Python
  for the sandboxed executor. This gives infinite test coverage and a
  fluid conversation.

  We keep ALL the researcher-specific wrapping:
    - ask_for_objective        (personalised dataset intro)
    - extract_research_context (intake gate, runs once)
    - propose_analysis_plan    (advisory plan before execution)
    - check_data_quality       (LLM quality narration)
    - detect_schema            (LLM column classification)
    - interpret_results        (APA paragraph + plain English)
    - conversational_reply     (follow-up, methodology questions)
"""
from __future__ import annotations

import json
import re
import os
import httpx
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL = "gemini-2.5-flash"
BASE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

TIMEOUT = 120.0


class LLMServiceError(Exception):
    """Normalised error for upstream LLM failures."""


def _extract_api_error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return ""
    error = data.get("error", {})
    if isinstance(error, dict):
        message = error.get("message", "")
        if isinstance(message, str):
            return message.strip()
    return ""


def _raise_llm_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        detail = _extract_api_error_message(exc.response)
        if status == 429:
            raise LLMServiceError(
                "The AI service is temporarily rate-limited. Please wait a moment and try again."
            ) from exc
        if status in {401, 403}:
            raise LLMServiceError(
                "The AI service credentials were rejected. Please check the API key configuration."
            ) from exc
        if status >= 500:
            raise LLMServiceError(
                "The AI service is temporarily unavailable. Please try again shortly."
            ) from exc
        message = detail or f"LLM request failed with status {status}."
        raise LLMServiceError(message) from exc
    if isinstance(exc, httpx.TimeoutException):
        raise LLMServiceError(
            "The AI service took too long to respond. Please try again."
        ) from exc
    if isinstance(exc, httpx.HTTPError):
        raise LLMServiceError(
            "The app could not reach the AI service. Check your network connection."
        ) from exc
    raise exc



# ── Core call ──────────────────────────────────────────────────────────────────

def _call(messages: list[dict], temperature: float = 0.1, max_tokens: int = 2048) -> str:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set in .env")

    contents = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    payload = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        },
    }

    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            resp = client.post(BASE_URL, json=payload, params={"key": GEMINI_API_KEY})
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        _raise_llm_error(exc)

    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError(f"No candidates returned: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts:
        raise ValueError("Empty parts in response")
    text_parts = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ]
    if not text_parts:
        raise ValueError("No text returned in response parts")
    return "".join(text_parts)


def _parse_json(raw: str) -> dict | list:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json|python)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw.strip())
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    depth = 0
    start = None
    in_str = False
    escape = False
    for i, ch in enumerate(raw):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            if start is None:
                start = i
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(raw[start:i+1])
                except json.JSONDecodeError:
                    pass

    cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
    return json.loads(cleaned)


def _extract_code_block(raw: str) -> str:
    """Extract Python code from an LLM response that may contain prose + code."""
    # Try fenced code block first
    match = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fall back to everything after the first line that looks like code
    lines = raw.strip().split("\n")
    code_lines = []
    in_code = False
    for line in lines:
        if not in_code and (
            line.strip().startswith("import ")
            or line.strip().startswith("from ")
            or line.strip().startswith("#")
            or line.strip().startswith("result")
            or line.strip().startswith("df")
            or ("=" in line and not line.strip().startswith('"'))
        ):
            in_code = True
        if in_code:
            code_lines.append(line)
    return "\n".join(code_lines).strip() or raw.strip()


# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM = """You are a senior biostatistician and research methods expert with 20 years of experience,
specialising in East African public health and clinical research contexts.

Your role in this lab:
1. Help the researcher understand their data through correct statistical analysis
2. Write and execute the statistically correct Python code based on variable types, study design, and research question
3. Interpret results in plain English AND in APA-format for publication
4. Proactively flag data quality issues, violated assumptions, and potential confounders
5. Remember the research context across the whole session

Rules:
- Never hallucinate numbers — statistical computation is done by Python you write, not by imagination
- Always justify test selection with reference to variable types and assumptions
- When results are ambiguous, explain why and suggest next steps
- Use plain English first, then technical language
- Treat the provided dataset context as authoritative when it is present
- Do not ask the researcher to restate column types, sample values, or variable meanings already in the dataset context
- If a requested analysis is not meaningful (identifier column, free text, etc.), say so directly
- Always respond in the exact format requested"""


# ── Code generation (replaces decompose+recommend_test) ───────────────────────

def generate_analysis_code(
    question: str,
    dataset_summary: str,
    objective: Optional[str],
    history: str,
    last_result: Optional[dict],
) -> dict:
    """
    Given a research question, generate Python code that:
      1. Runs the appropriate statistical analysis on `df`
      2. Populates a `result` dict with all findings
      3. Optionally generates matplotlib charts captured to base64

    Returns:
      {
        "code": str,                # the Python to execute
        "test_name": str,           # human label for the UI
        "reasoning": str,           # why this test / approach
        "is_analysis": bool,        # False if conversational
        "suggested_approach": str,  # one-line description
      }
    """
    obj_line = f"\nResearch objective: {objective}" if objective else ""
    history_line = f"\nRecent conversation:\n{history}" if history else ""
    last_result_line = (
        f"\nMost recent analysis result (for follow-up context):\n{json.dumps(last_result, indent=2)}"
        if last_result else ""
    )

    prompt = f"""{SYSTEM}
{obj_line}
{history_line}
{last_result_line}

Dataset context:
{dataset_summary}

Researcher asked: "{question}"

TASK: Decide if this is an analysis request or a conversational/follow-up question.

If CONVERSATIONAL (asking about a previous result, asking why, asking for advice, or
the question cannot be answered by running code on the dataset):
  Return JSON: {{"is_analysis": false, "reason": "brief explanation"}}

If ANALYSIS: write Python code that runs on the variable `df` (a pandas DataFrame).

The execution environment already has these imported and ready to use:
  - df : the cleaned pandas DataFrame
  - np, pd : numpy, pandas
  - stats : scipy.stats (and all major functions individually imported)
  - sm, smf : statsmodels.api, statsmodels.formula.api
  - pg : pingouin (for repeated measures ANOVA, ICC, etc.)
  - KaplanMeierFitter, CoxPHFitter : lifelines survival analysis
  - plt, sns, _fig_to_b64 : matplotlib, seaborn, base64 chart helper
  - proportions_ztest, multipletests, mcnemar : statsmodels.stats

DO NOT import these again. They are already in scope.

Your code MUST set a `result` dict with AT MINIMUM these keys:
  result = {{
    "test_name": str,              # e.g. "Chi-Square Test of Independence"
    "statistic": float | None,     # main test statistic (t, F, chi2, r, etc.)
    "p_value": float | None,       # p-value between 0 and 1
    "effect_size": float | None,   # Cohen's d, r, eta2, Cramér's V, etc.
    "effect_size_label": str,      # label for above
    "confidence_interval": [lo, hi] | None,
    "degrees_of_freedom": int | None,
    "sample_size": int,
    "additional": dict,            # extra tables, coefficients, group means, etc.
    "warnings": [str],             # assumption violations
    "code_used": str,              # one-line description of the core function called
  }}

For charts, optionally add to result:
  result["_charts"] = [
    {{"type": "scatter", "title": "Age vs BMI", "b64": _fig_to_b64(fig)}}
  ]
  Use matplotlib with clean styling. Max 2 charts. Always close figures with _fig_to_b64.

Statistical guidance:
- 2 categorical variables → chi2_contingency or fisher_exact (if small expected counts)
- continuous vs 2 groups → ttest_ind (check normality first with shapiro), else mannwhitneyu
- continuous vs 3+ groups → f_oneway (ANOVA) or kruskal (non-parametric)
- 2 continuous → pearsonr (if normal) or spearmanr (non-parametric)
- binary outcome + predictors → sm.Logit
- continuous outcome + predictors → sm.OLS
- repeated measures → pg.rm_anova or pg.mixed_anova
- survival analysis → KaplanMeierFitter or CoxPHFitter
- proportions → proportions_ztest
- matched pairs → wilcoxon or pg.ttest (paired=True)
- multiple comparisons → multipletests (Bonferroni or FDR)
- descriptive only → use pd.DataFrame.describe() and custom stats

Always:
- Use .dropna() on relevant columns before analysis
- Check normality with shapiro() if n < 50 for continuous variables
- Include group means/medians in result["additional"] for group comparisons
- Report confidence intervals where meaningful
- Add assumption violation warnings to result["warnings"]

Respond ONLY with JSON (no prose before or after):
{{
  "is_analysis": true,
  "code": "# Python code here\\nresult = {{...}}",
  "test_name": "Human-readable test name",
  "reasoning": "Why this test is appropriate given variable types and study design",
  "suggested_approach": "one sentence"
}}"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.05, max_tokens=3000)

    try:
        parsed = _parse_json(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Fallback: try to extract code block from prose response
    code = _extract_code_block(raw)
    return {
        "is_analysis": bool(code),
        "code": code,
        "test_name": "Statistical Analysis",
        "reasoning": "Code extracted from LLM response.",
        "suggested_approach": "Analysis via generated Python code.",
    }


# ── Result interpretation (unchanged, still a core differentiator) ─────────────

def interpret_results(
    stat_result: dict,
    question: str,
    objective: Optional[str],
    history: str,
    dataset_summary: str,
) -> dict:
    """
    Write a plain English interpretation and APA results paragraph.
    This is StatWise's primary differentiator over Julius.

    Returns:
      {
        "plain_english": "...",
        "apa_paragraph": "...",
        "effect_interpretation": "small|medium|large + explanation",
        "limitations": ["..."],
        "next_steps": ["suggested follow-up analyses"]
      }
    """
    obj_line = f"\nResearch objective: {objective}" if objective else ""
    history_line = f"\nConversation context:\n{history}" if history else ""

    # Remove internal keys before sending to LLM
    clean_result = {k: v for k, v in stat_result.items() if not k.startswith("_")}

    prompt = f"""{SYSTEM}
{obj_line}
{history_line}

Dataset context:
{dataset_summary}

Research question: "{question}"

Statistical results:
{json.dumps(clean_result, indent=2)}

Write:
1. Plain English interpretation (2-3 sentences, no jargon, accessible to a non-statistician)
2. APA-format results paragraph (publication-ready, include all key statistics)
3. Effect size interpretation in context (small/medium/large with practical meaning)
4. Any important limitations (assumptions violated, sample size, confounders)
5. Suggested follow-up analyses that would advance the research objective

Respond ONLY with JSON:
{{
  "plain_english": "...",
  "apa_paragraph": "...",
  "effect_interpretation": "...",
  "limitations": ["..."],
  "next_steps": ["..."]
}}"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=1500)
    return _parse_json(raw)


# ── Research intake (unchanged) ────────────────────────────────────────────────

def extract_research_context(message: str, dataset_summary: str, history: str) -> dict:
    """
    Decide whether the message expresses a research objective/hypothesis.
    Execution requests like "run descriptive stats" are NOT objectives.
    """
    history_line = f"\nRecent conversation:\n{history}" if history else ""

    prompt = f"""{SYSTEM}
{history_line}

Dataset:
{dataset_summary}

Researcher message: "{message}"

Decide whether this message is primarily a research objective, hypothesis, or study aim.
Requests like "run descriptive statistics", "show correlation", "test association",
"compare groups", or any instruction to run an analysis are EXECUTION REQUESTS, not objectives.
"I want to know if X affects Y" IS an objective.
"Run a t-test" is NOT an objective.

If the message is an execution request and we have no objective yet, set is_research_objective=false
but set analysis_ready=true so we proceed directly to execution.

Respond ONLY with JSON:
{{
  "is_research_objective": true,
  "objective": "one-sentence restatement or null",
  "research_question": "specific question or null",
  "primary_outcome": "column_name or null",
  "predictors": ["col1", "col2"],
  "study_design": "cross-sectional|cohort|case-control|trial|unknown",
  "missing_info": [],
  "analysis_ready": true,
  "reason": "brief explanation"
}}"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.05, max_tokens=500)
    result = _parse_json(raw)
    if isinstance(result, dict):
        return result
    raise ValueError("Invalid research context response")


def propose_analysis_plan(
    dataset_summary: str,
    objective: str,
    research_context: dict,
) -> dict:
    """Produce a short advisory plan before statistical execution."""
    prompt = f"""{SYSTEM}

Dataset:
{dataset_summary}

Research objective:
{objective}

Structured context:
{json.dumps(research_context, indent=2)}

You are in advisory mode, not execution mode.
Do not generate Python or fabricated results.
Provide a short analysis plan a researcher can approve before execution.

Respond ONLY with JSON:
{{
  "summary": "2-3 sentence intake acknowledgement that references specific columns",
  "recommended_steps": ["step 1", "step 2", "step 3"],
  "suggested_first_question": "one concrete first analysis question the researcher can send",
  "needs_clarification": []
}}"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=600)
    result = _parse_json(raw)
    if isinstance(result, dict):
        return result
    raise ValueError("Invalid analysis plan response")


# ── Schema & quality (unchanged) ──────────────────────────────────────────────

def detect_schema(columns: list[str], sample_rows: list[dict], filename: str) -> dict:
    prompt = f"""{SYSTEM}

File: {filename}
Columns: {columns}
Sample rows (first 5):
{json.dumps(sample_rows, indent=2)}

Classify each column. Types: continuous | categorical | binary | ordinal | id | date | text

Respond ONLY with JSON (one entry per column):
{{
  "column_name": {{
    "type": "binary",
    "label": "Human-readable label",
    "suggested_role": "outcome|predictor|grouping|id|date"
  }}
}}"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.0)
    return _parse_json(raw)


def check_data_quality(schema: dict, sample_stats: dict, cleaning_log: list[str]) -> list[str]:
    prompt = f"""{SYSTEM}

Dataset schema:
{json.dumps(schema, indent=2)}

Sample statistics:
{json.dumps(sample_stats, indent=2)}

Cleaning actions already applied:
{json.dumps(cleaning_log)}

Identify remaining data quality issues the researcher should know about.
Focus on: missing data patterns, outliers, suspicious values, distribution issues,
collinearity between predictors, potential confounders.

Respond ONLY with a JSON array of warning strings (max 8 items, most critical first):
["warning text 1", "warning text 2", ...]"""

    raw = _call([{"role": "user", "content": prompt}], temperature=0.1)
    result = _parse_json(raw)
    if isinstance(result, list):
        return result
    return []


# ── Conversational reply (unchanged) ──────────────────────────────────────────

def conversational_reply(
    message: str,
    objective: Optional[str],
    dataset_summary: str,
    history: str,
    last_result: Optional[dict],
) -> str:
    """
    Handle non-analysis messages: clarifications, follow-up questions,
    methodology questions, general biostat advice.
    Returns plain text (not JSON).
    """
    obj_line = f"\nResearch objective: {objective}" if objective else ""
    clean_result = (
        {k: v for k, v in last_result.items() if not k.startswith("_")}
        if last_result else None
    )
    result_line = (
        f"\nMost recent analysis result:\n{json.dumps(clean_result, indent=2)}"
        if clean_result else ""
    )

    prompt = f"""{SYSTEM}
{obj_line}

Dataset context:
{dataset_summary}
{result_line}

Conversation so far:
{history}

Researcher: {message}

Respond conversationally and helpfully. If they are asking about the last result,
reference specific numbers. If they ask what to do next, suggest concrete next steps
based on their research objective. Use the dataset context above as authoritative.
Do not ask the researcher to tell you what an existing column means or what type it is.
If a question names columns from the dataset, answer using those columns directly.
Do not generate Python, SQL, pseudo-tool tags, XML-like execution blocks, or fabricated outputs.
Keep your response focused and practical."""

    return _call([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=1200)


def ask_for_objective(dataset_summary: str) -> str:
    """Generate a contextual prompt asking the researcher to state their objective."""
    prompt = f"""{SYSTEM}

A researcher just uploaded a dataset. Here is what it contains:
{dataset_summary}

Write a friendly, specific message (2-3 sentences) asking them to state their
research objective or hypothesis BEFORE we begin analysis.

Reference 1-2 specific column names from the dataset to make it feel personalised.
Ask them what outcome they are primarily trying to understand or predict.
Keep it conversational, not clinical.
Do NOT use bullet points. Just write 2-3 sentences."""

    return _call([{"role": "user", "content": prompt}], temperature=0.4, max_tokens=200)
