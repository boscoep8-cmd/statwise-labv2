"""
session.py
----------
In-memory session store for a single-user lab environment.

The session holds everything the LLM needs across the whole conversation:
  - research_objective: the stated goal, set once at the start
  - dataset_context:    schema, column types, quality notes about the loaded file
  - history:            list of {role, content} pairs — the full conversation
  - cleaning_log:       list of cleaning actions applied to the dataset
  - last_result:        the most recent analysis result dict (for follow-up questions)
  - clarification_attempts: guards against the infinite clarification loop
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import json


@dataclass
class Session:
    research_objective: Optional[str] = None
    dataset_context: Optional[dict] = None   # populated on file upload
    cleaning_log: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)  # [{role, content}]
    last_result: Optional[dict] = None        # last analysis result dict
    research_context: dict[str, Any] = field(default_factory=dict)
    analysis_ready: bool = False
    quality_review_complete: bool = False
    quality_review_notes: list[str] = field(default_factory=list)
    clarification_attempts: int = 0           # FIX: escape the clarification loop

    # ── History helpers ──────────────────────────────────────────────────────

    def add_user(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.history.append({"role": "assistant", "content": content})

    def get_history_text(self, max_turns: int = 10) -> str:
        """Return the last N turns formatted as a readable string for prompts."""
        recent = self.history[-(max_turns * 2):]
        lines = []
        for msg in recent:
            label = "Researcher" if msg["role"] == "user" else "StatWise"
            lines.append(f"{label}: {msg['content']}")
        return "\n".join(lines)

    # ── Dataset context helpers ───────────────────────────────────────────────

    def set_dataset(
        self,
        filename: str,
        n_rows: int,
        n_cols: int,
        schema: dict,
        column_types: dict,
        quality_warnings: list[str],
        cleaning_log: list[str],
        sample_rows: list[dict],
    ) -> None:
        self.dataset_context = {
            "filename": filename,
            "n_rows": n_rows,
            "n_cols": n_cols,
            "schema": schema,
            "column_types": column_types,
            "quality_warnings": quality_warnings,
            "sample_rows": sample_rows,
        }
        self.cleaning_log = cleaning_log
        self.last_result = None
        self.research_objective = None
        self.research_context = {}
        self.analysis_ready = False
        self.quality_review_complete = False
        self.quality_review_notes = []
        self.clarification_attempts = 0

    def dataset_summary_for_prompt(self) -> str:
        """Compact schema string for insertion into LLM prompts."""
        if not self.dataset_context:
            return "No dataset loaded."
        ctx = self.dataset_context
        lines = [
            f"File: {ctx['filename']}  ({ctx['n_rows']:,} rows × {ctx['n_cols']} columns)",
            "",
            "Columns:",
        ]
        for col, info in ctx["schema"].items():
            ct = ctx["column_types"].get(col, {})
            col_type = ct.get("type", info.get("dtype", "?"))
            role = ct.get("suggested_role", "unknown")
            label = ct.get("label", col)
            n_unique = info.get("n_unique", "?")
            missing = info.get("missing_pct", 0)
            unique_vals = info.get("unique_values", [])
            val_hint = f"  values={unique_vals}" if unique_vals and len(unique_vals) <= 8 else ""
            lines.append(
                f"  • {col} [{col_type}]  label={label}  role={role}  n_unique={n_unique}  "
                f"missing={missing}%{val_hint}"
            )
        sample_rows = ctx.get("sample_rows", [])
        if sample_rows:
            lines.append("\nSample rows:")
            for i, row in enumerate(sample_rows[:3], start=1):
                lines.append(f"  Row {i}: {json.dumps(row, ensure_ascii=True)}")
        if ctx.get("quality_warnings"):
            lines.append("\nData quality warnings:")
            for w in ctx["quality_warnings"]:
                lines.append(f"  ⚠ {w}")
        return "\n".join(lines)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        self.research_objective = None
        self.dataset_context = None
        self.cleaning_log = []
        self.history = []
        self.last_result = None
        self.research_context = {}
        self.analysis_ready = False
        self.quality_review_complete = False
        self.quality_review_notes = []
        self.clarification_attempts = 0

    def reset_chat(self) -> None:
        """Keep dataset loaded but clear conversation."""
        self.history = []
        self.last_result = None
        self.research_objective = None
        self.research_context = {}
        self.analysis_ready = False
        self.quality_review_complete = False
        self.quality_review_notes = []
        self.clarification_attempts = 0


# ── Single global session ─────────────────────────────────────────────────────
_session = Session()


def get_session() -> Session:
    return _session
