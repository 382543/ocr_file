"""Excel Feedback AI: analyzes stored Excel workbooks and answers any question with grounded feedback."""

from __future__ import annotations

import json
import re
from typing import Any

from src.excel_ai.store import ExcelStore
from src.llm.base import BaseVisionLLM
from src.llm.providers import HeuristicFallbackLLM
from src.models import ExcelAnswer, ExcelChatMessage


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = re.sub(r"[^\d.\-]", "", val.replace(",", ""))
        if not cleaned or cleaned in {"-", "."}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _compute_workbook_stats(sheets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute per-sheet row counts and numeric column aggregations."""
    stats: dict[str, Any] = {}
    skip_numeric = {"document_id", "id", "file_hash", "classification_confidence", "extraction_confidence"}

    for sname, rows in sheets.items():
        numeric_cols: dict[str, list[float]] = {}
        for row in rows:
            for k, v in row.items():
                if k in skip_numeric:
                    continue
                num = _to_float(v)
                if num is not None:
                    numeric_cols.setdefault(k, []).append(num)

        col_aggs = {
            col: {
                "count": len(vals),
                "sum": round(sum(vals), 2),
                "avg": round(sum(vals) / len(vals), 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
            }
            for col, vals in numeric_cols.items()
            if vals
        }
        stats[sname] = {
            "row_count": len(rows),
            "numeric_summary": col_aggs,
        }
    return stats


def _find_matching_rows(
    question: str,
    sheets: dict[str, list[dict[str, Any]]],
    limit: int = 40,
) -> list[tuple[str, dict[str, Any]]]:
    tokens = [
        t
        for t in re.findall(r"[a-zA-Z0-9_]+", question.lower())
        if len(t) > 2 and t not in {"the", "and", "for", "about", "what", "give", "with", "from", "this", "that", "how", "can", "you", "excel", "file", "sheet", "feedback"}
    ]
    scored: list[tuple[int, str, dict[str, Any]]] = []
    for sname, rows in sheets.items():
        for row in rows:
            blob = " ".join(f"{k} {v}" for k, v in row.items() if v is not None).lower()
            score = sum(1 for tok in tokens if tok in blob)
            if sname.lower() in question.lower():
                score += 2
            scored.append((score, sname, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    matched = [(s, r) for sc, s, r in scored if sc > 0][:limit]
    if matched:
        return matched
    # Fallback: return sample rows from every sheet
    fallback: list[tuple[str, dict[str, Any]]] = []
    for sname, rows in sheets.items():
        for r in rows[:10]:
            fallback.append((sname, r))
    return fallback[:limit]


class ExcelFeedbackAgent:
    """Second AI agent that answers questions and gives actionable feedback on stored Excel files."""

    SYSTEM_PROMPT = (
        "You are an intelligent, practical Excel Analyst & Personal Advisor AI. "
        "You are given the sheets, rows, and computed numeric statistics from the user's stored Excel workbook. "
        "Answer any question clearly—whether it is career path advice based on resume data, "
        "financial/budget feedback on rent bills and invoices, anomaly detection, or data summaries. "
        "Ground every number and claim in the workbook data provided. Return strict JSON only."
    )

    def __init__(self, llm: BaseVisionLLM, store: ExcelStore) -> None:
        self.llm = llm
        self.store = store

    def ask(
        self,
        question: str,
        *,
        file_id: str | None = None,
        sheet_name: str | None = None,
        history: list[ExcelChatMessage] | None = None,
    ) -> ExcelAnswer:
        """Analyze the target Excel workbook and produce grounded answer + feedback."""
        stored = self.store.resolve_file(file_id)
        sheets = self.store.load_sheets(stored, sheet_name=sheet_name)
        stats = _compute_workbook_stats(sheets)
        matched = _find_matching_rows(question, sheets)

        if isinstance(self.llm, HeuristicFallbackLLM):
            return self._answer_heuristically(
                question=question,
                stored=stored,
                sheets=sheets,
                stats=stats,
                matched=matched,
            )

        history_text = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in (history or [])[-6:]
        )

        # Compact payload of sheet rows (preferring matched rows, keeping total size bounded)
        compact_sheets: dict[str, Any] = {}
        for sname, rows in sheets.items():
            compact_sheets[sname] = rows[:30]

        prompt = (
            "ASK_EXCEL_AI\n"
            f"WORKBOOK: {stored.file_name}\n"
            f"SHEETS_OVERVIEW: {json.dumps(stats, ensure_ascii=False)}\n\n"
            f"TOP_RELEVANT_ROWS: {json.dumps([{'sheet': s, 'row': r} for s, r in matched[:25]], ensure_ascii=False, default=str)}\n\n"
            f"SHEET_SAMPLES: {json.dumps(compact_sheets, ensure_ascii=False, default=str)[:12000]}\n\n"
        )
        if history_text:
            prompt += f"CONVERSATION_HISTORY:\n{history_text}\n\n"

        prompt += (
            f"USER_QUESTION: {question}\n\n"
            "Return JSON with exact keys:\n"
            "{\n"
            '  "answer": "<clear, helpful, grounded response addressing the question directly>",\n'
            '  "feedback_points": ["<specific actionable recommendation or observation 1>", "..."],\n'
            '  "metrics": {"<metric_name>": <value>},\n'
            '  "referenced_sheets": ["<sheet_name>"]\n'
            "}"
        )

        raw = self.llm.generate_json(prompt, system_prompt=self.SYSTEM_PROMPT)
        return ExcelAnswer(
            file_id=stored.file_id,
            file_name=stored.file_name,
            question=question,
            answer=str(raw.get("answer") or "Analyzed workbook successfully."),
            feedback_points=[str(p) for p in (raw.get("feedback_points") or [])],
            metrics=raw.get("metrics") if isinstance(raw.get("metrics"), dict) else stats,
            referenced_sheets=[str(s) for s in (raw.get("referenced_sheets") or list(sheets.keys()))],
            matched_rows_count=len(matched),
            provider=self.llm.name,
        )

    def _answer_heuristically(
        self,
        *,
        question: str,
        stored: Any,
        sheets: dict[str, list[dict[str, Any]]],
        stats: dict[str, Any],
        matched: list[tuple[str, dict[str, Any]]],
    ) -> ExcelAnswer:
        q_lower = question.lower()
        feedback_points: list[str] = []
        metrics: dict[str, Any] = {}
        referenced_sheets: list[str] = []

        is_career = any(
            kw in q_lower
            for kw in ("career", "resume", "cv", "job", "skill", "role", "hiring", "candidate", "interview", "growth")
        )
        is_bill = any(
            kw in q_lower
            for kw in ("bill", "rent", "invoice", "receipt", "spend", "expense", "cost", "money", "payment", "budget", "tax", "utility", "due")
        )

        sections: list[str] = []

        # 1. Career / Resume Analysis
        resume_rows = sheets.get("resume", [])
        if not resume_rows:
            # Also search generic sheets if someone uploaded a custom HR/resume Excel file
            for sname, rows in sheets.items():
                if any("skill" in str(k).lower() or "experience" in str(k).lower() or "role" in str(k).lower() for r in rows for k in r):
                    resume_rows.extend(rows)
                    if sname not in referenced_sheets:
                        referenced_sheets.append(sname)
        elif "resume" not in referenced_sheets:
            referenced_sheets.append("resume")

        if is_career and resume_rows:
            for r in resume_rows[:5]:
                name = r.get("full_name") or r.get("name") or r.get("candidate") or "Candidate"
                role = r.get("current_role") or r.get("role") or "Not specified"
                exp = _to_float(r.get("total_experience_years") or r.get("experience"))
                raw_skills = str(r.get("skills") or "")
                skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
                skills_lower = {s.lower() for s in skills}

                sections.append(
                    f"Candidate Profile ({name}): Current role '{role}'"
                    + (f" with {exp:g} years of experience" if exp is not None else "")
                    + (f"; listed skills: {', '.join(skills)}." if skills else ".")
                )

                # Suggest tailored career paths based on skills + experience
                suggested_paths: list[str] = []
                if {"python", "fastapi"} & skills_lower or "backend" in str(role).lower():
                    suggested_paths.append("Senior / Staff Backend Engineer (API & Distributed Systems)")
                if {"ocr", "ai", "ml", "llm", "langchain", "tensorflow"} & skills_lower or "python" in skills_lower:
                    suggested_paths.append("AI / Document Automation Engineer (LLM + OCR Pipelines)")
                if exp is not None and exp >= 4:
                    suggested_paths.append("Tech Lead / Solutions Architect")
                if not suggested_paths:
                    suggested_paths.append("Mid-to-Senior Specialist in your core domain")

                feedback_points.append(
                    f"{name} — Recommended career paths: {'; '.join(suggested_paths)}."
                )

                # High-leverage skill gaps
                growth_skills = []
                for target in ("Docker/Kubernetes", "Cloud Architecture (AWS/GCP)", "System Design", "CI/CD & Automated Testing", "LLM Evaluation"):
                    short = target.split()[0].lower()
                    if not any(short in sk for sk in skills_lower):
                        growth_skills.append(target)
                if growth_skills:
                    feedback_points.append(
                        f"{name} — High-impact skills to strengthen next: {', '.join(growth_skills[:3])}."
                    )

                missing_profile = [f for f in ("email", "phone", "location", "education", "summary") if not r.get(f)]
                if missing_profile:
                    feedback_points.append(
                        f"{name} — Resume completeness feedback: add missing fields ({', '.join(missing_profile)}) so recruiters and ATS filters don't skip your profile."
                    )

            metrics["candidates_analyzed"] = len(resume_rows)

        # 2. Bill / Rent / Invoice / Expense Analysis
        bill_sheets = [s for s in ("rent_bill", "invoice", "receipt") if s in sheets and sheets[s]]
        if not bill_sheets and is_bill:
            # Support custom uploaded spreadsheets with amount/cost/rent/bill columns
            for sname, rows in sheets.items():
                if sname == "All_Documents":
                    continue
                if any(
                    any(tok in str(k).lower() for tok in ("amount", "total", "rent", "bill", "cost", "price", "expense"))
                    for r in rows
                    for k in r
                ):
                    bill_sheets.append(sname)

        if (is_bill or not is_career) and bill_sheets:
            grand_total = 0.0
            sheet_totals: dict[str, float] = {}
            for sname in bill_sheets:
                if sname not in referenced_sheets:
                    referenced_sheets.append(sname)
                rows = sheets[sname]
                s_total = 0.0
                for r in rows:
                    amt = (
                        _to_float(r.get("total_amount"))
                        or _to_float(r.get("amount"))
                        or _to_float(r.get("total"))
                        or _to_float(r.get("cost"))
                        or 0.0
                    )
                    s_total += amt
                    if sname == "rent_bill":
                        rent_val = _to_float(r.get("rent_amount"))
                        util_val = _to_float(r.get("utility_charges"))
                        if rent_val and util_val and rent_val > 0:
                            ratio = (util_val / rent_val) * 100.0
                            metrics["utility_to_rent_pct"] = round(ratio, 1)
                            if ratio > 15.0:
                                feedback_points.append(
                                    f"Rent bill ({r.get('billing_period') or r.get('file_name')}): utility charges are {ratio:.1f}% of base rent — worth auditing electricity/maintenance breakdown."
                                )
                            else:
                                feedback_points.append(
                                    f"Rent bill ({r.get('billing_period') or r.get('file_name')}): utility-to-rent ratio is healthy at {ratio:.1f}%."
                                )
                        if not r.get("due_date"):
                            feedback_points.append(
                                f"Rent bill ({r.get('file_name')}): missing due_date — confirm payment deadline with landlord to avoid late fees."
                            )
                    if sname == "invoice":
                        sub = _to_float(r.get("subtotal"))
                        tax = _to_float(r.get("tax_amount"))
                        if sub and tax and sub > 0:
                            tax_pct = (tax / sub) * 100.0
                            feedback_points.append(
                                f"Invoice {r.get('invoice_number') or r.get('file_name')} ({r.get('vendor_name') or 'Vendor'}): effective tax rate is {tax_pct:.1f}% on subtotal {sub:,.2f}."
                            )

                sheet_totals[sname] = round(s_total, 2)
                grand_total += s_total

            metrics["bill_totals_by_category"] = sheet_totals
            metrics["combined_bill_total"] = round(grand_total, 2)
            breakdown = ", ".join(f"{k}: {v:,.2f}" for k, v in sheet_totals.items())
            sections.append(
                f"Financial & Bill Summary across {len(bill_sheets)} sheet(s): {breakdown} (Combined Total: {grand_total:,.2f})."
            )

        # 3. General Workbook / Matched Rows Fallback
        if not sections:
            for sname in sheets:
                if sname not in referenced_sheets:
                    referenced_sheets.append(sname)
            sheet_desc = ", ".join(f"{s} ({len(rows)} rows)" for s, rows in sheets.items())
            sections.append(f"Workbook '{stored.file_name}' contains: {sheet_desc}.")
            if matched:
                preview_lines = []
                for sname, row in matched[:5]:
                    compact = ", ".join(
                        f"{k}={v}" for k, v in row.items() if v not in (None, "", []) and k != "extracted_json"
                    )
                    preview_lines.append(f"[{sname}] {compact[:180]}")
                feedback_points.extend(preview_lines)
            metrics["sheet_stats"] = stats

        if not feedback_points:
            feedback_points.append(
                "All sheets parsed cleanly. Configure GEMINI_API_KEY, OPENAI_API_KEY, or Ollama in .env for deeper narrative reasoning."
            )

        return ExcelAnswer(
            file_id=stored.file_id,
            file_name=stored.file_name,
            question=question,
            answer=" ".join(sections),
            feedback_points=feedback_points,
            metrics=metrics,
            referenced_sheets=referenced_sheets or list(sheets.keys()),
            matched_rows_count=len(matched),
            provider=self.llm.name,
        )
