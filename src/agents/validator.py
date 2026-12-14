"""Deterministic schema and business-rule validation agent."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from src.models import (
    ExtractionResult,
    ValidationIssue,
    ValidationResult,
    WorkflowDefinition,
)


def _is_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value.strip())
        return True
    except ValueError:
        return False


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


class ValidationAgent:
    """Validates extracted data against workflow field schemas and domain rules."""

    def validate(
        self,
        workflow: WorkflowDefinition,
        extraction: ExtractionResult,
        *,
        min_confidence: float | None = None,
    ) -> ValidationResult:
        issues: list[ValidationIssue] = []
        data = extraction.data

        threshold = min_confidence if min_confidence is not None else workflow.min_confidence
        if extraction.overall_confidence < threshold:
            issues.append(
                ValidationIssue(
                    field="__confidence__",
                    message=(
                        f"Extraction confidence {extraction.overall_confidence:.2f} "
                        f"is below threshold {threshold:.2f}."
                    ),
                    severity="error",
                )
            )

        # Field-level schema validation
        for spec in workflow.fields:
            val = data.get(spec.name)
            is_missing = val is None or (isinstance(val, str) and not val.strip())

            if spec.required and is_missing:
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Required field '{spec.name}' is missing.",
                        severity="error",
                    )
                )
                continue

            if is_missing:
                continue

            if spec.field_type == "number" and _to_number(val) is None:
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Expected numeric value, got {val!r}.",
                        severity="error",
                    )
                )
            elif spec.field_type == "integer":
                num = _to_number(val)
                if num is None or not num.is_integer():
                    issues.append(
                        ValidationIssue(
                            field=spec.name,
                            message=f"Expected integer value, got {val!r}.",
                            severity="error",
                        )
                    )
            elif spec.field_type == "date" and not _is_iso_date(val):
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Expected ISO date YYYY-MM-DD, got {val!r}.",
                        severity="error",
                    )
                )
            elif spec.field_type == "boolean" and not isinstance(val, bool):
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Expected boolean value, got {val!r}.",
                        severity="error",
                    )
                )
            elif spec.field_type == "list" and not isinstance(val, list):
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Expected list value, got {type(val).__name__}.",
                        severity="error",
                    )
                )

            if spec.regex and isinstance(val, str) and not re.match(spec.regex, val):
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Value {val!r} does not match pattern {spec.regex}.",
                        severity="error",
                    )
                )

            if spec.allowed_values and str(val) not in spec.allowed_values:
                issues.append(
                    ValidationIssue(
                        field=spec.name,
                        message=f"Value {val!r} not in allowed values {spec.allowed_values}.",
                        severity="error",
                    )
                )

        # Cross-field domain rules
        for rule in workflow.validation_rules:
            self._check_rule(rule.rule_type, rule.params, rule.message, data, issues)

        has_errors = any(issue.severity == "error" for issue in issues)
        return ValidationResult(is_valid=not has_errors, issues=issues)

    @staticmethod
    def _check_rule(
        rule_type: str,
        params: dict[str, Any],
        message: str,
        data: dict[str, Any],
        issues: list[ValidationIssue],
    ) -> None:
        if rule_type == "sum_equals":
            parts = params.get("parts", [])
            total_key = params.get("total", "")
            tolerance = float(params.get("tolerance", 0.02))
            total_val = _to_number(data.get(total_key))
            if total_val is None:
                return
            part_vals = [_to_number(data.get(p)) for p in parts]
            # Only enforce when at least the primary part is present
            if any(v is None for v in part_vals):
                return
            expected = sum(v for v in part_vals if v is not None)
            if abs(expected - total_val) > tolerance:
                issues.append(
                    ValidationIssue(
                        field=total_key,
                        message=f"{message} (got {' + '.join(str(v) for v in part_vals)} = {expected:.2f} vs {total_val:.2f})",
                        severity="error",
                    )
                )

        elif rule_type == "date_lte":
            earlier_key = params.get("earlier", "")
            later_key = params.get("later", "")
            earlier_raw = data.get(earlier_key)
            later_raw = data.get(later_key)
            if _is_iso_date(earlier_raw) and _is_iso_date(later_raw):
                if date.fromisoformat(earlier_raw) > date.fromisoformat(later_raw):
                    issues.append(
                        ValidationIssue(
                            field=later_key,
                            message=f"{message} ({earlier_raw} > {later_raw})",
                            severity="error",
                        )
                    )

        elif rule_type == "non_negative":
            for field in params.get("fields", []):
                num = _to_number(data.get(field))
                if num is not None and num < 0:
                    issues.append(
                        ValidationIssue(
                            field=field,
                            message=f"{message} ({field}={num})",
                            severity="error",
                        )
                    )

        elif rule_type == "non_empty_if":
            cond_field = params.get("if_field", "")
            cond_val = params.get("equals")
            target_field = params.get("then_required", "")
            if data.get(cond_field) == cond_val and not data.get(target_field):
                issues.append(
                    ValidationIssue(
                        field=target_field,
                        message=message,
                        severity="error",
                    )
                )
