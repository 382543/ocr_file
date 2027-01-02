"""Allowlisted, read-only retrieval and deterministic workbook calculations."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

from sqlalchemy import func, select
from src.assistant.corpus import AssistantCorpus
from src.db.orm import (
    DocumentRecord,
    ExtractedGenericRecord,
    IdentityDocumentRecord,
    InvoiceLineItemRecord,
    InvoiceRecord,
    ReceiptRecord,
)
from src.db.repository import DigitizationRepository
from src.excel_ai.store import ExcelStore


class AssistantToolError(ValueError):
    """Raised when a requested assistant data operation is invalid."""


_TABLE_FIELDS: dict[str, tuple[type[Any], dict[str, Any]]] = {
    "documents": (
        DocumentRecord,
        {
            "id": DocumentRecord.id,
            "file_name": DocumentRecord.file_name,
            "doc_type": DocumentRecord.doc_type,
            "status": DocumentRecord.status,
            "created_at": DocumentRecord.created_at,
            "updated_at": DocumentRecord.updated_at,
            "db_table": DocumentRecord.db_table,
            "db_record_id": DocumentRecord.db_record_id,
        },
    ),
    "invoices": (
        InvoiceRecord,
        {
            "id": InvoiceRecord.id,
            "document_id": InvoiceRecord.document_id,
            "invoice_number": InvoiceRecord.invoice_number,
            "vendor_name": InvoiceRecord.vendor_name,
            "customer_name": InvoiceRecord.customer_name,
            "issue_date": InvoiceRecord.issue_date,
            "due_date": InvoiceRecord.due_date,
            "currency": InvoiceRecord.currency,
            "subtotal": InvoiceRecord.subtotal,
            "tax_amount": InvoiceRecord.tax_amount,
            "total_amount": InvoiceRecord.total_amount,
        },
    ),
    "invoice_line_items": (
        InvoiceLineItemRecord,
        {
            "id": InvoiceLineItemRecord.id,
            "invoice_id": InvoiceLineItemRecord.invoice_id,
            "description": InvoiceLineItemRecord.description,
            "quantity": InvoiceLineItemRecord.quantity,
            "unit_price": InvoiceLineItemRecord.unit_price,
            "amount": InvoiceLineItemRecord.amount,
        },
    ),
    "receipts": (
        ReceiptRecord,
        {
            "id": ReceiptRecord.id,
            "document_id": ReceiptRecord.document_id,
            "merchant_name": ReceiptRecord.merchant_name,
            "transaction_date": ReceiptRecord.transaction_date,
            "receipt_number": ReceiptRecord.receipt_number,
            "currency": ReceiptRecord.currency,
            "subtotal": ReceiptRecord.subtotal,
            "tax_amount": ReceiptRecord.tax_amount,
            "total_amount": ReceiptRecord.total_amount,
            "payment_method": ReceiptRecord.payment_method,
        },
    ),
    "identity_documents": (
        IdentityDocumentRecord,
        {
            "id": IdentityDocumentRecord.id,
            "document_id": IdentityDocumentRecord.document_id,
            "id_type": IdentityDocumentRecord.id_type,
            "id_number": IdentityDocumentRecord.id_number,
            "full_name": IdentityDocumentRecord.full_name,
            "date_of_birth": IdentityDocumentRecord.date_of_birth,
            "issuing_country": IdentityDocumentRecord.issuing_country,
            "issue_date": IdentityDocumentRecord.issue_date,
            "expiry_date": IdentityDocumentRecord.expiry_date,
        },
    ),
    "extracted_records": (
        ExtractedGenericRecord,
        {
            "id": ExtractedGenericRecord.id,
            "document_id": ExtractedGenericRecord.document_id,
            "doc_type": ExtractedGenericRecord.doc_type,
            "natural_key": ExtractedGenericRecord.natural_key,
            "payload_json": ExtractedGenericRecord.payload_json,
        },
    ),
}
_FILTER_OPERATORS = {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in"}
_AGGREGATES = {"count", "sum", "avg", "min", "max"}
_NUMERIC_FIELDS = {
    "invoices": {"subtotal", "tax_amount", "total_amount"},
    "invoice_line_items": {"quantity", "unit_price", "amount"},
    "receipts": {"subtotal", "tax_amount", "total_amount"},
}
_WORKBOOK_OPERATIONS = {"sum", "average", "min", "max", "count"}
_STRING_FIELDS = {
    "documents": {"file_name", "doc_type", "status", "db_table", "db_record_id"},
    "invoices": {
        "invoice_number",
        "vendor_name",
        "customer_name",
        "issue_date",
        "due_date",
        "currency",
    },
    "invoice_line_items": {"description"},
    "receipts": {"merchant_name", "transaction_date", "receipt_number", "currency", "payment_method"},
    "identity_documents": {
        "id_type",
        "id_number",
        "full_name",
        "date_of_birth",
        "issuing_country",
        "issue_date",
        "expiry_date",
    },
    "extracted_records": {"doc_type", "natural_key"},
}


class AssistantTools:
    """Execute only declared data tools against existing stored sources."""

    def __init__(
        self,
        repository: DigitizationRepository,
        excel_store: ExcelStore,
        corpus: AssistantCorpus,
    ) -> None:
        self.repository = repository
        self.excel_store = excel_store
        self.corpus = corpus

    def search_documents(self, query: str, limit: int = 8) -> dict[str, Any]:
        """Return semantically retrieved evidence with stable source locators."""
        if not isinstance(query, str) or not query.strip():
            raise AssistantToolError("Search query must not be empty.")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 20:
            raise AssistantToolError("Search limit must be between 1 and 20.")
        chunks = self.corpus.search(query.strip(), limit=limit)
        return {
            "results": [
                {
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "similarity": chunk.similarity,
                }
                for chunk in chunks
            ]
        }

    def query_records(
        self,
        table: str,
        *,
        filters: list[dict[str, Any]] | None = None,
        aggregate: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Run an allowlisted ORM SELECT or full-match aggregate."""
        if not isinstance(table, str) or table not in _TABLE_FIELDS:
            raise AssistantToolError(f"Table '{table}' is not available to the assistant.")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
            raise AssistantToolError("Row limit must be between 1 and 100.")

        model, fields = _TABLE_FIELDS[table]
        filter_list = [] if filters is None else filters
        criteria = self._build_filters(filter_list, fields, table)
        with self.repository.session_factory() as session:
            matched_records = session.execute(
                select(func.count()).select_from(model).where(*criteria)
            ).scalar_one()
            if aggregate is not None:
                function, field_name, expression = self._build_aggregate(
                    table, aggregate, fields, model
                )
                value = session.execute(
                    select(expression).select_from(model).where(*criteria)
                ).scalar_one()
                return {
                    "table": table,
                    "aggregate": {
                        "function": function,
                        "field": field_name,
                        "value": self._json_value(value),
                        "matched_records": matched_records,
                    },
                    "source": {
                        "kind": "sql",
                        "table": table,
                        "filters": filter_list,
                        "matched_records": matched_records,
                    },
                }

            rows = session.execute(
                select(model)
                .where(*criteria)
                .order_by(model.id)
                .limit(limit + 1)
            ).scalars().all()
        truncated = len(rows) > limit
        return {
            "table": table,
            "rows": [
                {
                    **{field: self._json_value(getattr(row, field)) for field in fields},
                    "source": {
                        "kind": "sql",
                        "table": table,
                        "record_id": self._json_value(row.id),
                    },
                }
                for row in rows[:limit]
            ],
            "matched_records": matched_records,
            "truncated": truncated,
            "source": {"kind": "sql", "table": table},
        }

    def analyze_workbook(
        self,
        file_id: str,
        sheet_name: str,
        operation: str,
        column: str | None = None,
        *,
        group_by: str | None = None,
    ) -> dict[str, Any]:
        """Calculate full-sheet numeric metrics with workbook row locators."""
        if not isinstance(operation, str) or operation not in _WORKBOOK_OPERATIONS:
            raise AssistantToolError(
                f"Unsupported workbook operation '{operation}'. "
                f"Choose one of: {', '.join(sorted(_WORKBOOK_OPERATIONS))}."
            )
        if not isinstance(file_id, str) or not isinstance(sheet_name, str):
            raise AssistantToolError("Workbook file_id and sheet_name must be text.")
        if column is not None and not isinstance(column, str):
            raise AssistantToolError("Workbook column must be text.")
        if group_by is not None and not isinstance(group_by, str):
            raise AssistantToolError("Workbook group_by must be text.")
        if operation != "count" and (not isinstance(column, str) or not column.strip()):
            raise AssistantToolError(f"Column is required for the {operation} operation.")
        try:
            workbook = self.excel_store.resolve_file(file_id)
        except FileNotFoundError as exc:
            message = str(exc)
            if message.startswith("No Excel files stored yet."):
                message = "No stored workbook was found. Upload an .xlsx/.csv file first."
            raise AssistantToolError(message) from exc
        if sheet_name not in workbook.sheets:
            raise AssistantToolError(
                f"Sheet '{sheet_name}' was not found in workbook '{workbook.file_name}'."
            )

        groups: dict[str, dict[str, Any]] = {}
        totals = self._new_workbook_stats()
        first_row: int | None = None
        last_row: int | None = None
        for current_sheet, row_number, row in self.excel_store.iter_sheet_rows(workbook):
            if current_sheet != sheet_name:
                continue
            first_row = row_number if first_row is None else first_row
            last_row = row_number
            if column and column not in row:
                raise AssistantToolError(
                    f"Column '{column}' was not found in sheet '{sheet_name}'."
                )
            if group_by and group_by not in row:
                raise AssistantToolError(
                    f"Group column '{group_by}' was not found in sheet '{sheet_name}'."
                )
            self._add_workbook_row(totals, row_number, row, operation, column)
            if group_by:
                name = self._group_value(row.get(group_by))
                stats = groups.setdefault(name, self._new_workbook_stats())
                self._add_workbook_row(stats, row_number, row, operation, column)

        locator = {
            "kind": "workbook",
            "file_id": workbook.file_id,
            "file_name": workbook.file_name,
            "sheet_name": sheet_name,
            "first_row": first_row,
            "last_row": last_row,
        }
        if group_by:
            return {
                "operation": operation,
                "column": column,
                "group_by": group_by,
                "analyzed_rows": totals["rows"],
                "groups": {
                    name: {
                        **self._workbook_result(operation, stats),
                        "analyzed_rows": stats["rows"],
                        "first_row": stats["first_row"],
                        "last_row": stats["last_row"],
                    }
                    for name, stats in groups.items()
                },
                "source": locator,
            }
        return {
            "operation": operation,
            "column": column,
            "analyzed_rows": totals["rows"],
            **self._workbook_result(operation, totals),
            "source": locator,
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a model tool call through a fixed name and argument schema."""
        if not isinstance(arguments, dict):
            raise AssistantToolError("Tool arguments must be a JSON object.")
        if name == "search_documents":
            self._reject_extra_keys(arguments, {"query", "limit"})
            return self.search_documents(**arguments)
        if name == "query_records":
            self._reject_extra_keys(arguments, {"table", "filters", "aggregate", "limit"})
            if "table" not in arguments:
                raise AssistantToolError("The query_records tool requires a table.")
            return self.query_records(**arguments)
        if name == "analyze_workbook":
            self._reject_extra_keys(
                arguments, {"file_id", "sheet_name", "operation", "column", "group_by"}
            )
            required = {"file_id", "sheet_name", "operation"}
            if not required.issubset(arguments):
                raise AssistantToolError("Workbook tools require file_id, sheet_name, and operation.")
            return self.analyze_workbook(**arguments)
        raise AssistantToolError(f"Unknown assistant tool '{name}'.")

    @staticmethod
    def _build_filters(
        filters: list[dict[str, Any]], fields: dict[str, Any], table: str
    ) -> list[Any]:
        if not isinstance(filters, list) or len(filters) > 10:
            raise AssistantToolError("Filters must be a list containing at most 10 conditions.")
        criteria: list[Any] = []
        for item in filters:
            if not isinstance(item, dict) or set(item) != {"field", "op", "value"}:
                raise AssistantToolError("Each filter requires exactly field, op, and value.")
            field, operator, value = item["field"], item["op"], item["value"]
            if not isinstance(field, str) or field not in fields:
                raise AssistantToolError(f"Field '{field}' is not available for this table.")
            if not isinstance(operator, str) or operator not in _FILTER_OPERATORS:
                raise AssistantToolError(f"Filter operator '{operator}' is not supported.")
            column = fields[field]
            if operator == "contains":
                if field not in _STRING_FIELDS.get(table, set()):
                    raise AssistantToolError("The contains filter requires a text field.")
                if not isinstance(value, str):
                    raise AssistantToolError("The contains filter requires a text value.")
                criteria.append(column.contains(value, autoescape=True))
            elif operator == "in":
                if (
                    not isinstance(value, list)
                    or not value
                    or len(value) > 100
                    or not all(isinstance(item, (str, int, float, bool)) for item in value)
                ):
                    raise AssistantToolError("The in filter requires 1 to 100 scalar values.")
                criteria.append(column.in_(value))
            else:
                if isinstance(value, (dict, list)):
                    raise AssistantToolError("Filter values must be scalar.")
                expression = {
                    "eq": column.__eq__,
                    "ne": column.__ne__,
                    "gt": column.__gt__,
                    "gte": column.__ge__,
                    "lt": column.__lt__,
                    "lte": column.__le__,
                }.get(operator)
                if expression is None:
                    raise AssistantToolError(f"Filter operator '{operator}' is not supported.")
                criteria.append(expression(value))
        return criteria

    @staticmethod
    def _build_aggregate(
        table: str,
        aggregate: dict[str, Any],
        fields: dict[str, Any],
        model: type[Any],
    ) -> tuple[str, str | None, Any]:
        if (
            not isinstance(aggregate, dict)
            or set(aggregate) - {"function", "field"}
            or "function" not in aggregate
        ):
            raise AssistantToolError("Aggregate requires a function and optional field.")
        function = aggregate["function"]
        field = aggregate.get("field")
        if not isinstance(function, str) or function not in _AGGREGATES:
            raise AssistantToolError(f"Aggregate function '{function}' is not supported.")
        if function == "count" and field is None:
            return function, None, func.count(model.id)
        if not isinstance(field, str) or field not in fields:
            raise AssistantToolError(f"Aggregate field '{field}' is not available for this table.")
        if function in {"sum", "avg"} and field not in _NUMERIC_FIELDS.get(table, set()):
            raise AssistantToolError(f"{function} requires an allowlisted numeric field.")
        expression = {
            "count": func.count,
            "sum": func.sum,
            "avg": func.avg,
            "min": func.min,
            "max": func.max,
        }[function](fields[field])
        return function, field, expression

    @staticmethod
    def _new_workbook_stats() -> dict[str, Any]:
        return {
            "rows": 0,
            "first_row": None,
            "last_row": None,
            "count": 0,
            "numeric_count": 0,
            "sum": 0.0,
            "min": None,
            "max": None,
            "ignored": 0,
        }

    @classmethod
    def _add_workbook_row(
        cls,
        stats: dict[str, Any],
        row_number: int,
        row: dict[str, Any],
        operation: str,
        column: str | None,
    ) -> None:
        stats["rows"] += 1
        if stats["first_row"] is None:
            stats["first_row"] = row_number
        stats["last_row"] = row_number
        if operation == "count":
            if column is None or row.get(column) not in (None, ""):
                stats["count"] += 1
            else:
                stats["ignored"] += 1
            return
        number = cls._numeric_value(row.get(column))
        if number is None:
            stats["ignored"] += 1
            return
        stats["numeric_count"] += 1
        stats["sum"] += number
        stats["min"] = number if stats["min"] is None else min(stats["min"], number)
        stats["max"] = number if stats["max"] is None else max(stats["max"], number)

    @staticmethod
    def _workbook_result(operation: str, stats: dict[str, Any]) -> dict[str, Any]:
        if operation == "count":
            return {
                "value": stats["count"],
                "counted_values": stats["count"],
                "ignored_values": stats["ignored"],
            }
        if not stats["numeric_count"]:
            raise AssistantToolError("No numeric values were found for this workbook operation.")
        if operation == "sum":
            result = stats["sum"]
        elif operation == "average":
            result = stats["sum"] / stats["numeric_count"]
        elif operation == "min":
            result = stats["min"]
        else:
            result = stats["max"]
        return {
            "value": result,
            "numeric_values": stats["numeric_count"],
            "ignored_values": stats["ignored"],
        }

    @staticmethod
    def _numeric_value(value: Any) -> float | None:
        if value in (None, "") or isinstance(value, bool):
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    @staticmethod
    def _group_value(value: Any) -> str:
        return "(blank)" if value in (None, "") else str(value)

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, dict):
            return {key: AssistantTools._json_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [AssistantTools._json_value(item) for item in value]
        return value

    @staticmethod
    def _reject_extra_keys(arguments: dict[str, Any], allowed: set[str]) -> None:
        extra = set(arguments) - allowed
        if extra:
            raise AssistantToolError(
                "Unexpected tool argument(s): " + ", ".join(sorted(extra))
            )
