# StatWise Lab

A research-grade AI statistical analysis environment.
**FastAPI + Jinja2 + Gemini + sandboxed Python execution.**

---

## What changed in v2

### Architecture

```
Old (v1):
  Question → decompose_question() → recommend_test() → STAT_REGISTRY[fn]()

New (v2):
  Question → generate_analysis_code() → execute_code() [sandboxed subprocess]
```

**Why this matters:** The old architecture was limited to 11 hard-coded tests.
The new architecture lets the LLM write arbitrary Python — unlimited tests, survival
analysis, mixed models, custom metrics, anything in the scientific Python ecosystem.

### What we kept (our advantages over Julius AI)

| Feature | StatWise v2 | Julius AI |
|---|---|---|
| APA results paragraph | ✅ | ❌ |
| Data quality review before analysis | ✅ | ❌ |
| Research objective framing | ✅ | ❌ |
| Effect size interpretation in context | ✅ | ❌ |
| Clickable next-steps chaining | ✅ | ❌ |
| Assumption violation warnings | ✅ | ❌ |
| Sandboxed code execution | ✅ | ✅ |
| Unlimited statistical tests | ✅ | ✅ |

### Bugs fixed

1. **Clarification loop** — `clarification_attempts` counter escapes after 2 turns
2. **Quality gate blocks natural language** — `_is_affirmative()` now uses prefix matching
3. **Analysis results not in history** — interpreter output now saved to session history
4. **Conversational replies silent** — all paths return `data.message` or `type=analysis`

---

## Setup

```bash
git clone https://github.com/boscoep8-cmd/statwise-lab
cd statwise-lab
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: GEMINI_API_KEY=your_key_here
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000

---

## Architecture

```
User uploads CSV/XLSX/SAV/DTA
        ↓
ingest.py  →  clean_dataframe()  →  build_schema()
        ↓
llm.py     →  detect_schema()   (LLM classifies columns)
           →  check_data_quality() (LLM flags issues)
        ↓
Session stores: filename, schema, column_types, quality_warnings,
                research_objective, full chat history, last result
        ↓
User asks a question
        ↓
llm.py → generate_analysis_code()    ← NEW: LLM writes Python
        ↓
executor.py → execute_code()         ← NEW: runs in sandboxed subprocess
        ↓
llm.py → interpret_results()         (plain English + APA + limitations + next steps)
       → auto_chart_from_result()    (matplotlib charts → base64 PNG)
        ↓
Result rendered in chat — next steps are clickable to chain analyses
```

---

## Key files

| File | What it does |
|---|---|
| `services/llm.py` → `generate_analysis_code()` | LLM writes Python for the sandbox |
| `services/executor.py` | Runs generated code in a safe subprocess |
| `services/llm.py` → `interpret_results()` | APA paragraphs + plain English |
| `services/ingest.py` | Dataset loading and cleaning |
| `services/charts.py` | Fallback chart generation |
| `services/session.py` | In-memory session with history |
| `main.py` → `/chat` | Full pipeline with all gates fixed |

---

## Supported file formats

`.csv` · `.xlsx` · `.xls` · `.sav` (SPSS) · `.dta` (Stata)

## Statistical tests (now unlimited via code generation)

The executor sandbox includes:
- `scipy.stats` — all standard parametric and non-parametric tests
- `statsmodels` — regression, GLM, time series, proportions tests
- `pingouin` — repeated measures ANOVA, ICC, partial correlations
- `lifelines` — Kaplan-Meier, Cox proportional hazards
- `pandas` + `numpy` — custom calculations
# statwise-labv2
