"""
main.py
-------
StatWise Lab — bare-bones single-user analysis environment.

Architecture change from v1:
  Old: decompose_question → recommend_test → STAT_REGISTRY[fn]()
  New: generate_analysis_code → executor.execute_code()

  This gives unlimited statistical coverage. The LLM writes Python.
  Python runs it in a sandbox. We keep all the researcher-specific
  wrapping: quality review, objective framing, APA interpretation.

Bug fixes vs v1:
  1. Clarification loop: clarification_attempts counter forces escape after 2 turns
  2. _is_affirmative: broadened with prefix matching to catch natural language
  3. Quality gate: also matches prefix, not just exact strings
  4. Analysis results saved to session.history so follow-ups have context
  5. Frontend always receives either data.message or data.type==="analysis"
"""

import os
import uuid
import json
import logging
import traceback
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

from services.session import get_session
from services.ingest import (
    load_dataframe, clean_dataframe, build_schema,
    build_basic_column_types, build_sample_stats,
)
from services.executor import execute_code
from services.charts import auto_chart_from_result
from services import llm

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("statwise_lab")

app = FastAPI(title="StatWise Lab")

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".sav", ".dta"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _user_safe_error_message(error: Exception) -> str:
    if isinstance(error, llm.LLMServiceError):
        return str(error)
    return "Something went wrong while processing your request."


def _log_internal_error(context: str, error: Exception) -> None:
    logger.error("%s: %s", context, error)
    traceback.print_exception(type(error), error, error.__traceback__)


def _is_affirmative(message: str) -> bool:
    """FIX: broadened to catch natural language, not just exact strings."""
    msg = message.strip().lower()
    exact = {
        "yes", "y", "ok", "okay", "proceed", "continue", "go ahead",
        "approve", "approved", "use current cleaned dataset", "sure",
        "sounds good", "lets go", "let's go", "fine", "alright",
        "yep", "yeah", "absolutely", "correct",
    }
    if msg in exact:
        return True
    # Prefix match for natural phrases
    prefixes = ("proceed", "yes", "ok", "continue", "go ahead", "sure",
                "please proceed", "let's", "lets")
    return any(msg.startswith(p) for p in prefixes)


def _is_negative(message: str) -> bool:
    msg = message.strip().lower()
    exact = {
        "no", "n", "stop", "wait", "not yet", "don't proceed",
        "do not proceed", "hold on", "pause",
    }
    if msg in exact:
        return True
    return any(msg.startswith(p) for p in ("no,", "no ", "stop,", "wait,"))


def _build_analysis_plan_message(plan: dict) -> str:
    summary = plan.get("summary", "").strip()
    steps = plan.get("recommended_steps", []) or []
    suggestion = plan.get("suggested_first_question", "").strip()

    parts = [summary] if summary else []
    if steps:
        parts.append("Recommended plan:\n" + "\n".join(f"- {s}" for s in steps[:4]))
    if suggestion:
        parts.append(f"A good first analysis question: **{suggestion}**")
    return "\n\n".join(p for p in parts if p).strip()


def _build_quality_review_message(session) -> str:
    warnings = (session.dataset_context or {}).get("quality_warnings", [])[:4]
    if not warnings:
        return ""
    bullets = "\n".join(f"- {w}" for w in warnings)
    return (
        "Before we run analysis, I want to flag a few data quality issues:\n"
        f"{bullets}\n\n"
        "Reply **proceed** to continue with the current cleaned dataset, "
        "or tell me what you'd like to address first."
    )


# ── Pages ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    session = get_session()
    return templates.TemplateResponse(request, "index.html", {"session": session})


# ── Dataset upload ─────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    session = get_session()
    ext = Path(file.filename or "").suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            {"ok": False, "error": f"Unsupported file type '{ext}'."},
            status_code=400,
        )

    save_path = UPLOAD_DIR / f"{uuid.uuid4()}{ext}"
    contents = await file.read()
    mb = len(contents) / (1024 * 1024)
    if mb > 100:
        return JSONResponse(
            {"ok": False, "error": f"File too large ({mb:.1f} MB). Max 100 MB."},
            status_code=413,
        )

    with open(save_path, "wb") as f:
        f.write(contents)

    try:
        df = load_dataframe(str(save_path))
        df, cleaning_log = clean_dataframe(df)

        schema = build_schema(df)
        column_types = build_basic_column_types(df)
        sample_rows = df.head(5).fillna("").to_dict(orient="records")
        sample_stats = build_sample_stats(df, schema)

        # LLM schema enhancement (best-effort)
        try:
            llm_types = llm.detect_schema(list(df.columns), sample_rows, file.filename or "upload")
            for col in df.columns:
                if col in llm_types:
                    column_types[col] = llm_types[col]
        except Exception:
            pass

        # Quality warnings (best-effort)
        quality_warnings: list[str] = []
        try:
            quality_warnings = llm.check_data_quality(schema, sample_stats, cleaning_log)
        except Exception:
            pass

        session.set_dataset(
            filename=file.filename or "upload",
            n_rows=len(df),
            n_cols=len(df.columns),
            schema=schema,
            column_types=column_types,
            quality_warnings=quality_warnings,
            cleaning_log=cleaning_log,
            sample_rows=sample_rows,
        )
        session.dataset_context["_file_path"] = str(save_path)

        try:
            obj_prompt = llm.ask_for_objective(session.dataset_summary_for_prompt())
        except Exception:
            obj_prompt = (
                f"Dataset loaded: {file.filename} ({len(df):,} rows × {len(df.columns)} columns). "
                "Before we begin analysis, please state your research objective or hypothesis. "
                "What outcome are you primarily trying to understand?"
            )

        session.add_assistant(obj_prompt)

        return JSONResponse({
            "ok": True,
            "filename": file.filename,
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "columns": list(df.columns),
            "cleaning_log": cleaning_log,
            "quality_warnings": quality_warnings,
            "assistant_message": obj_prompt,
        })

    except Exception as e:
        _log_internal_error("Upload failed", e)
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


# ── Chat ───────────────────────────────────────────────────────────────────────

@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    message: str = body.get("message", "").strip()
    if not message:
        return JSONResponse({"ok": False, "error": "Empty message."}, status_code=400)

    session = get_session()
    session.add_user(message)

    # ── Step 1: no dataset → conversational only ──────────────────────────
    if not session.dataset_context:
        try:
            reply = llm.conversational_reply(
                message=message,
                objective=session.research_objective,
                dataset_summary="No dataset loaded yet.",
                history=session.get_history_text(),
                last_result=session.last_result,
            )
        except Exception as e:
            _log_internal_error("Conversational reply failed (no dataset)", e)
            reply = _user_safe_error_message(e)
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    dataset_summary = session.dataset_summary_for_prompt()
    history_text = session.get_history_text(max_turns=6)

    # ── Step 2: research-intake gate (runs at most once) ──────────────────
    if not session.research_objective:
        try:
            research_context = llm.extract_research_context(
                message=message,
                dataset_summary=dataset_summary,
                history=history_text,
            )
        except Exception as e:
            _log_internal_error("Research intake failed", e)
            research_context = {
                "is_research_objective": False,
                "analysis_ready": True,  # fail open — let them proceed
                "missing_info": [],
            }

        # If it's a pure execution request with no objective yet, set a
        # generic objective and let them proceed rather than blocking.
        if research_context.get("analysis_ready") and not research_context.get("is_research_objective"):
            session.research_objective = "Exploratory analysis"
            session.research_context = research_context
            session.analysis_ready = True
            # Fall through to analysis below

        elif not research_context.get("is_research_objective") and not research_context.get("analysis_ready"):
            reply = (
                "Before I run analysis, it helps to know your research objective.\n\n"
                "For example:\n"
                "- I want to understand whether price differs by category.\n"
                "- My primary question is whether malaria rates differ by region.\n"
                "- I want to describe the distribution before modelling.\n\n"
                "Or just send your first analysis question and I'll get started."
            )
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

        else:
            session.research_objective = research_context.get("objective") or message
            session.research_context = research_context
            session.analysis_ready = bool(research_context.get("analysis_ready", True))

            plan_message = ""
            try:
                plan = llm.propose_analysis_plan(
                    dataset_summary=dataset_summary,
                    objective=session.research_objective,
                    research_context=research_context,
                )
                plan_message = _build_analysis_plan_message(plan)
            except Exception as e:
                _log_internal_error("Analysis planning failed", e)
                plan_message = (
                    f"Got it. I've captured your research objective as: **{session.research_objective}**\n\n"
                    "Now ask your first analysis question."
                )

            # Check quality warnings gate
            if session.dataset_context.get("quality_warnings") and not session.quality_review_complete:
                session.analysis_ready = False
                quality_message = _build_quality_review_message(session)
                reply = f"{plan_message}\n\n{quality_message}".strip()
            elif not session.analysis_ready:
                reply = (
                    f"{plan_message}\n\n"
                    "Now ask your first analysis question."
                )
            else:
                reply = plan_message

            session.add_assistant(reply)
            return JSONResponse({
                "ok": True,
                "type": "objective_set",
                "message": reply,
                "objective": session.research_objective,
            })

    # ── Step 3: quality-review gate ───────────────────────────────────────
    if session.dataset_context.get("quality_warnings") and not session.quality_review_complete:
        if _is_affirmative(message):
            session.quality_review_complete = True
            session.analysis_ready = True
            reply = (
                "Understood — proceeding with the current cleaned dataset.\n\n"
                "Ask your first analysis question."
            )
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

        if _is_negative(message):
            reply = (
                "Sure. Tell me which issue you want to address first "
                "and I'll help you plan it."
            )
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

        # Any other message at this stage: show warnings once more but also
        # let them through if they seem to be asking an analysis question.
        # FIX: Don't permanently block — treat as implicit proceed after 1 reminder.
        session.quality_review_complete = True
        session.analysis_ready = True
        # Fall through to analysis

    # ── Step 4: clarification gate (with escape counter) ──────────────────
    if not session.analysis_ready:
        session.clarification_attempts += 1

        # FIX: After 2 user replies in clarification mode, just proceed.
        if session.clarification_attempts >= 2:
            session.analysis_ready = True
            reply = (
                "I have enough context to start. Ask your first analysis question."
            )
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

        try:
            updated_context = llm.extract_research_context(
                message=message,
                dataset_summary=dataset_summary,
                history=history_text,
            )
        except Exception as e:
            _log_internal_error("Research clarification failed", e)
            updated_context = {"analysis_ready": True, "missing_info": []}

        if updated_context.get("is_research_objective") or updated_context.get("analysis_ready"):
            session.research_context.update(updated_context)
            if updated_context.get("objective"):
                session.research_objective = updated_context["objective"]
            session.analysis_ready = True
            reply = (
                "Thanks — that gives me enough context.\n\n"
                "Ask your first analysis question."
            )
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

        missing = session.research_context.get("missing_info", []) or ["your primary outcome or study aim"]
        reply = (
            "Just a bit more context before I run analysis:\n"
            + "\n".join(f"- {item}" for item in missing[:3])
        )
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    # ── Step 5: load dataframe ─────────────────────────────────────────────
    file_path = session.dataset_context.get("_file_path")
    if not file_path or not os.path.exists(file_path):
        reply = "The dataset file is no longer available. Please re-upload it."
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    df = load_dataframe(file_path)
    df, _ = clean_dataframe(df)

    # ── Step 6: generate analysis code ────────────────────────────────────
    try:
        code_result = llm.generate_analysis_code(
            question=message,
            dataset_summary=dataset_summary,
            objective=session.research_objective,
            history=history_text,
            last_result=session.last_result,
        )
    except Exception as e:
        _log_internal_error("Code generation failed", e)
        # Fall back to conversational
        try:
            reply = llm.conversational_reply(
                message=message,
                objective=session.research_objective,
                dataset_summary=dataset_summary,
                history=history_text,
                last_result=session.last_result,
            )
        except Exception as e2:
            reply = _user_safe_error_message(e2)
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    # ── Step 7: conversational question → no code to run ──────────────────
    if not code_result.get("is_analysis", True):
        try:
            reply = llm.conversational_reply(
                message=message,
                objective=session.research_objective,
                dataset_summary=dataset_summary,
                history=history_text,
                last_result=session.last_result,
            )
        except Exception as e:
            reply = _user_safe_error_message(e)
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    # ── Step 8: execute the generated code ────────────────────────────────
    code = code_result.get("code", "")
    if not code:
        reply = "I wasn't able to generate analysis code for that question. Could you rephrase it?"
        session.add_assistant(reply)
        return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    exec_result = execute_code(code, df)

    if not exec_result["ok"]:
        # Execution failed — try once to fix the code
        error_msg = exec_result.get("error", "")
        logger.warning("Code execution failed: %s", error_msg[:500])

        try:
            fix_result = llm.generate_analysis_code(
                question=(
                    f"The previous code failed with this error:\n{error_msg[:800]}\n\n"
                    f"Original question: {message}\n"
                    "Please write corrected code."
                ),
                dataset_summary=dataset_summary,
                objective=session.research_objective,
                history=history_text,
                last_result=session.last_result,
            )
            if fix_result.get("is_analysis") and fix_result.get("code"):
                exec_result = execute_code(fix_result["code"], df)
                if exec_result["ok"]:
                    code_result = fix_result
                    code = fix_result["code"]
        except Exception:
            pass

        if not exec_result["ok"]:
            # Final fallback: conversational
            try:
                reply = llm.conversational_reply(
                    message=message,
                    objective=session.research_objective,
                    dataset_summary=dataset_summary,
                    history=history_text,
                    last_result=session.last_result,
                )
            except Exception as e:
                reply = _user_safe_error_message(e)
            session.add_assistant(reply)
            return JSONResponse({"ok": True, "type": "conversation", "message": reply})

    stat_dict = exec_result["result"]

    # Ensure required keys exist with safe defaults
    stat_dict.setdefault("test_name", code_result.get("test_name", "Statistical Analysis"))
    stat_dict.setdefault("statistic", None)
    stat_dict.setdefault("p_value", None)
    stat_dict.setdefault("effect_size", None)
    stat_dict.setdefault("effect_size_label", "")
    stat_dict.setdefault("confidence_interval", None)
    stat_dict.setdefault("degrees_of_freedom", None)
    stat_dict.setdefault("sample_size", len(df))
    stat_dict.setdefault("additional", {})
    stat_dict.setdefault("warnings", [])
    stat_dict.setdefault("code_used", code.strip()[:500])

    # Extract charts from result (set by the generated code)
    charts = stat_dict.pop("_charts", [])

    # If no charts were generated, try auto-chart based on result shape
    if not charts:
        charts = auto_chart_from_result(df, stat_dict, code_result)

    # ── Step 9: interpret results (APA + plain English) ───────────────────
    try:
        interpretation = llm.interpret_results(
            stat_result=stat_dict,
            question=message,
            objective=session.research_objective,
            history=history_text,
            dataset_summary=dataset_summary,
        )
    except Exception as e:
        _log_internal_error("Interpretation failed", e)
        interpretation = {
            "plain_english": "Analysis complete. See the statistics above for results.",
            "apa_paragraph": "",
            "effect_interpretation": "",
            "limitations": [],
            "next_steps": [],
        }

    # Build recommendation dict for frontend (mirrors old shape for compatibility)
    recommendation = {
        "function_name": "dynamic_code_execution",
        "test_name": stat_dict["test_name"],
        "reasoning": code_result.get("reasoning", ""),
        "params": {},
        "assumptions": [],
        "alternatives": [],
    }

    # ── Step 10: save to session history ──────────────────────────────────
    # FIX: save result to history so follow-up questions have full context
    session.last_result = {
        "question": message,
        "recommendation": recommendation,
        "stat_result": stat_dict,
        "interpretation": interpretation,
    }
    summary_for_history = interpretation.get("plain_english", stat_dict.get("test_name", "Analysis complete."))
    session.add_assistant(summary_for_history)

    return JSONResponse({
        "ok": True,
        "type": "analysis",
        "question": message,
        "recommendation": recommendation,
        "stat_result": stat_dict,
        "interpretation": interpretation,
        "charts": charts,
        "code": code,
    })


# ── Session management ─────────────────────────────────────────────────────────

@app.post("/reset")
async def reset():
    session = get_session()
    session.reset()
    return JSONResponse({"ok": True, "message": "Session fully reset."})


@app.post("/reset-chat")
async def reset_chat():
    session = get_session()
    session.reset_chat()
    return JSONResponse({"ok": True, "message": "Chat cleared. Dataset still loaded."})


@app.get("/session-info")
async def session_info():
    session = get_session()
    return JSONResponse({
        "has_dataset": session.dataset_context is not None,
        "filename": session.dataset_context.get("filename") if session.dataset_context else None,
        "n_rows": session.dataset_context.get("n_rows") if session.dataset_context else None,
        "research_objective": session.research_objective,
        "n_messages": len(session.history),
        "cleaning_log": session.cleaning_log,
        "quality_warnings": session.dataset_context.get("quality_warnings", []) if session.dataset_context else [],
    })
