"""Repository providing idempotent upserts and queries across document and domain tables."""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from src.db.orm import (
    DocumentRecord,
    ExtractedGenericRecord,
    IdentityDocumentRecord,
    InvoiceLineItemRecord,
    InvoiceRecord,
    ReceiptRecord,
)
from src.models import (
    AuditStep,
    DigitizationResult,
    DigitizationStatus,
    ValidationIssue,
    WorkflowDefinition,
)


class DuplicateNaturalKeyError(Exception):
    """Raised when an automated upsert finds another document with the same key."""


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _is_unique_violation(exc: IntegrityError, dialect_name: str) -> bool:
    original = exc.orig
    if dialect_name == "mysql":
        args = getattr(original, "args", ())
        return bool(args) and args[0] == 1062
    if dialect_name == "postgresql":
        return (
            getattr(original, "sqlstate", None)
            or getattr(original, "pgcode", None)
        ) == "23505"
    if dialect_name == "sqlite":
        return "UNIQUE constraint failed" in str(original)
    return False


def _mark_duplicate_review(result: DigitizationResult, doc_type: str) -> None:
    if result.validation is None:
        raise RuntimeError("A duplicate can only be flagged after validation.")
    message = (
        f"A {doc_type} record with the same natural key "
        "already exists; review before replacing it."
    )
    result.status = DigitizationStatus.NEEDS_REVIEW
    result.error_message = message
    result.validation.is_valid = False
    result.validation.issues.append(
        ValidationIssue(field="__duplicate__", message=message, severity="error")
    )
    result.audit_trail.append(
        AuditStep(stage="duplicate_check", status="warning", detail=message)
    )


class DigitizationRepository:
    """Handles persistence of document runs and domain record upserts."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def save_run(
        self,
        result: DigitizationResult,
        workflow: WorkflowDefinition | None = None,
    ) -> DigitizationResult:
        """Persist document metadata and, when completed, upsert into the domain table."""
        with self.session_factory() as session:
            doc_row = session.execute(
                select(DocumentRecord).where(DocumentRecord.file_hash == result.file_hash)
            ).scalar_one_or_none()

            if doc_row is None:
                doc_row = DocumentRecord(file_hash=result.file_hash, file_name=result.file_name, doc_type=result.classification.doc_type, status=result.status.value)
                session.add(doc_row)

            session.flush()

            if (
                result.status == DigitizationStatus.COMPLETED
                and workflow is not None
                and result.extraction is not None
                and result.validation is not None
            ):
                duplicate = self._find_domain_record(
                    session, workflow, result.extraction.data, result.file_hash
                )
                if duplicate is not None and duplicate.document_id != doc_row.id:
                    _mark_duplicate_review(result, workflow.doc_type)

            doc_row.file_name = result.file_name
            doc_row.doc_type = result.classification.doc_type
            doc_row.status = result.status.value
            doc_row.classification_confidence = result.classification.confidence
            doc_row.extraction_confidence = (
                result.extraction.overall_confidence if result.extraction else 0.0
            )
            doc_row.ocr_engine = result.ocr.engine
            doc_row.ocr_text = result.ocr.full_text
            doc_row.extracted_json = result.extraction.data if result.extraction else None
            doc_row.validation_issues_json = (
                [i.model_dump(mode="json") for i in result.validation.issues]
                if result.validation
                else None
            )
            doc_row.audit_trail_json = [s.model_dump(mode="json") for s in result.audit_trail]
            doc_row.error_message = result.error_message
            session.flush()

            if (
                result.status == DigitizationStatus.COMPLETED
                and workflow is not None
                and result.extraction is not None
            ):
                try:
                    with session.begin_nested():
                        table_name, record_id = self._upsert_domain(
                            session,
                            workflow,
                            doc_row.id,
                            result.extraction.data,
                            result.file_hash,
                            reject_existing=True,
                        )
                except DuplicateNaturalKeyError:
                    _mark_duplicate_review(result, workflow.doc_type)
                    doc_row.status = result.status.value
                    doc_row.validation_issues_json = [
                        issue.model_dump(mode="json")
                        for issue in result.validation.issues
                    ] if result.validation else None
                    doc_row.error_message = result.error_message
                except IntegrityError as exc:
                    if not _is_unique_violation(exc, session.get_bind().dialect.name):
                        raise
                    _mark_duplicate_review(result, workflow.doc_type)
                    doc_row.status = result.status.value
                    doc_row.validation_issues_json = [
                        issue.model_dump(mode="json")
                        for issue in result.validation.issues
                    ] if result.validation else None
                    doc_row.error_message = result.error_message
                else:
                    doc_row.db_table = table_name
                    doc_row.db_record_id = record_id
                    result.db_table = table_name
                    result.db_record_id = record_id

            result.audit_trail.append(
                AuditStep(
                    stage="database_upsert",
                    status="ok" if result.status == DigitizationStatus.COMPLETED else "warning",
                    detail=(
                        f"Saved document_id={doc_row.id} -> "
                        f"{result.db_table or 'documents'}#{result.db_record_id or doc_row.id}"
                    ),
                )
            )
            doc_row.audit_trail_json = [s.model_dump(mode="json") for s in result.audit_trail]

            session.commit()
            result.document_id = doc_row.id
            return result

    def _find_domain_record(
        self,
        session: Session,
        workflow: WorkflowDefinition,
        data: dict[str, Any],
        file_hash: str,
    ) -> Any | None:
        if workflow.target_table == "invoices":
            invoice_number = str(data.get("invoice_number") or file_hash[:12])
            vendor_name = str(data.get("vendor_name") or "Unknown Vendor")
            return session.execute(
                select(InvoiceRecord).where(
                    InvoiceRecord.invoice_number == invoice_number,
                    InvoiceRecord.vendor_name == vendor_name,
                )
            ).scalar_one_or_none()

        if workflow.target_table == "receipts":
            merchant = str(data.get("merchant_name") or "Unknown Merchant")
            transaction_date = str(data.get("transaction_date") or "1970-01-01")
            total_amount = _to_float(data.get("total_amount")) or 0.0
            return session.execute(
                select(ReceiptRecord).where(
                    ReceiptRecord.merchant_name == merchant,
                    ReceiptRecord.transaction_date == transaction_date,
                    ReceiptRecord.total_amount == total_amount,
                )
            ).scalar_one_or_none()

        if workflow.target_table == "identity_documents":
            id_type = str(data.get("id_type") or "national_id")
            id_number = str(data.get("id_number") or file_hash[:12])
            return session.execute(
                select(IdentityDocumentRecord).where(
                    IdentityDocumentRecord.id_type == id_type,
                    IdentityDocumentRecord.id_number == id_number,
                )
            ).scalar_one_or_none()

        key_parts = [
            str(data[key]) for key in workflow.upsert_key if data.get(key) is not None
        ]
        natural_key = "|".join(key_parts) if key_parts else file_hash
        return session.execute(
            select(ExtractedGenericRecord).where(
                ExtractedGenericRecord.doc_type == workflow.doc_type,
                ExtractedGenericRecord.natural_key == natural_key,
            )
        ).scalar_one_or_none()

    def approve_and_upsert(
        self,
        document_id: int,
        workflow: WorkflowDefinition,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Human-in-the-loop approval: apply optional field edits and commit to domain table."""
        with self.session_factory() as session:
            doc_row = session.get(DocumentRecord, document_id)
            if doc_row is None:
                raise KeyError(f"Document {document_id} not found.")

            data = dict(doc_row.extracted_json or {})
            if overrides:
                data.update(overrides)

            table_name, record_id = self._upsert_domain(
                session, workflow, doc_row.id, data, doc_row.file_hash
            )
            doc_row.extracted_json = data
            doc_row.status = DigitizationStatus.COMPLETED.value
            doc_row.db_table = table_name
            doc_row.db_record_id = record_id
            issues = list(doc_row.validation_issues_json or [])
            doc_row.validation_issues_json = [
                issue for issue in issues if issue.get("field") != "__duplicate__"
            ]
            if len(doc_row.validation_issues_json) != len(issues):
                doc_row.error_message = None
                audit_trail = list(doc_row.audit_trail_json or [])
                audit_trail.append(
                    AuditStep(
                        stage="duplicate_approved",
                        status="ok",
                        detail="Duplicate record approved and upserted.",
                    ).model_dump(mode="json")
                )
                doc_row.audit_trail_json = audit_trail
            session.commit()
            return self._serialize_document(doc_row)

    def _upsert_domain(
        self,
        session: Session,
        workflow: WorkflowDefinition,
        document_id: int,
        data: dict[str, Any],
        file_hash: str,
        *,
        reject_existing: bool = False,
    ) -> tuple[str, str]:
        table = workflow.target_table

        if table == "invoices":
            inv_num = str(data.get("invoice_number") or file_hash[:12])
            vendor = str(data.get("vendor_name") or "Unknown Vendor")
            row = session.execute(
                select(InvoiceRecord).where(
                    InvoiceRecord.invoice_number == inv_num,
                    InvoiceRecord.vendor_name == vendor,
                )
            ).scalar_one_or_none()
            if reject_existing and row is not None and row.document_id != document_id:
                raise DuplicateNaturalKeyError
            if row is None:
                row = InvoiceRecord(
                    document_id=document_id,
                    invoice_number=inv_num,
                    vendor_name=vendor,
                    total_amount=_to_float(data.get("total_amount")) or 0.0,
                )
                session.add(row)
            row.document_id = document_id
            row.customer_name = data.get("customer_name")
            row.issue_date = data.get("issue_date")
            row.due_date = data.get("due_date")
            row.currency = str(data.get("currency") or "USD")
            row.subtotal = _to_float(data.get("subtotal"))
            row.tax_amount = _to_float(data.get("tax_amount"))
            row.total_amount = _to_float(data.get("total_amount")) or 0.0

            row.line_items.clear()
            for item in data.get("line_items") or []:
                if isinstance(item, dict):
                    row.line_items.append(
                        InvoiceLineItemRecord(
                            description=str(item.get("description") or ""),
                            quantity=_to_float(item.get("quantity")),
                            unit_price=_to_float(item.get("unit_price")),
                            amount=_to_float(item.get("amount")),
                        )
                    )
            session.flush()
            return "invoices", str(row.id)

        if table == "receipts":
            merchant = str(data.get("merchant_name") or "Unknown Merchant")
            tx_date = str(data.get("transaction_date") or "1970-01-01")
            total = _to_float(data.get("total_amount")) or 0.0
            row = session.execute(
                select(ReceiptRecord).where(
                    ReceiptRecord.merchant_name == merchant,
                    ReceiptRecord.transaction_date == tx_date,
                    ReceiptRecord.total_amount == total,
                )
            ).scalar_one_or_none()
            if reject_existing and row is not None and row.document_id != document_id:
                raise DuplicateNaturalKeyError
            if row is None:
                row = ReceiptRecord(
                    document_id=document_id,
                    merchant_name=merchant,
                    transaction_date=tx_date,
                    total_amount=total,
                )
                session.add(row)
            row.document_id = document_id
            row.receipt_number = data.get("receipt_number")
            row.currency = str(data.get("currency") or "USD")
            row.subtotal = _to_float(data.get("subtotal"))
            row.tax_amount = _to_float(data.get("tax_amount"))
            row.payment_method = data.get("payment_method")
            row.items_json = data.get("items") if isinstance(data.get("items"), list) else None
            session.flush()
            return "receipts", str(row.id)

        if table == "identity_documents":
            id_type = str(data.get("id_type") or "national_id")
            id_number = str(data.get("id_number") or file_hash[:12])
            row = session.execute(
                select(IdentityDocumentRecord).where(
                    IdentityDocumentRecord.id_type == id_type,
                    IdentityDocumentRecord.id_number == id_number,
                )
            ).scalar_one_or_none()
            if reject_existing and row is not None and row.document_id != document_id:
                raise DuplicateNaturalKeyError
            if row is None:
                row = IdentityDocumentRecord(
                    document_id=document_id,
                    id_type=id_type,
                    id_number=id_number,
                    full_name=str(data.get("full_name") or "Unknown"),
                )
                session.add(row)
            row.document_id = document_id
            row.full_name = str(data.get("full_name") or row.full_name)
            row.date_of_birth = data.get("date_of_birth")
            row.issuing_country = data.get("issuing_country")
            row.issue_date = data.get("issue_date")
            row.expiry_date = data.get("expiry_date")
            session.flush()
            return "identity_documents", str(row.id)

        # Generic table for any custom workflow
        key_parts = [str(data.get(k)) for k in workflow.upsert_key if data.get(k) is not None]
        natural_key = "|".join(key_parts) if key_parts else file_hash
        row = session.execute(
            select(ExtractedGenericRecord).where(
                ExtractedGenericRecord.doc_type == workflow.doc_type,
                ExtractedGenericRecord.natural_key == natural_key,
            )
        ).scalar_one_or_none()
        if reject_existing and row is not None and row.document_id != document_id:
            raise DuplicateNaturalKeyError
        if row is None:
            row = ExtractedGenericRecord(
                document_id=document_id,
                doc_type=workflow.doc_type,
                natural_key=natural_key,
                payload_json=data,
            )
            session.add(row)
        else:
            row.document_id = document_id
            row.payload_json = data
        session.flush()
        return "extracted_records", str(row.id)

    def get_document(self, document_id: int) -> dict[str, Any] | None:
        with self.session_factory() as session:
            row = session.get(DocumentRecord, document_id)
            return self._serialize_document(row) if row else None

    def delete_document(self, document_id: int, file_hash: str) -> bool:
        """Delete a single matching upload. Foreign keys cascade only to rows it owns."""
        with self.session_factory.begin() as session:
            result = session.execute(
                delete(DocumentRecord).where(
                    DocumentRecord.id == document_id, DocumentRecord.file_hash == file_hash
                )
            )
            return result.rowcount == 1

    def list_documents(
        self, *, doc_type: str | None = None, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            stmt = select(DocumentRecord).order_by(DocumentRecord.id.desc()).limit(limit)
            if doc_type:
                stmt = stmt.where(DocumentRecord.doc_type == doc_type)
            if status:
                stmt = stmt.where(DocumentRecord.status == status)
            rows = session.execute(stmt).scalars().all()
            return [self._serialize_document(r) for r in rows]

    def list_domain_records(self, doc_type: str, limit: int = 100) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            if doc_type == "invoice":
                rows = session.execute(
                    select(InvoiceRecord).order_by(InvoiceRecord.id.desc()).limit(limit)
                ).scalars().all()
                return [
                    {
                        "id": r.id,
                        "document_id": r.document_id,
                        "invoice_number": r.invoice_number,
                        "vendor_name": r.vendor_name,
                        "customer_name": r.customer_name,
                        "issue_date": r.issue_date,
                        "due_date": r.due_date,
                        "currency": r.currency,
                        "subtotal": r.subtotal,
                        "tax_amount": r.tax_amount,
                        "total_amount": r.total_amount,
                        "line_items": [
                            {
                                "description": li.description,
                                "quantity": li.quantity,
                                "unit_price": li.unit_price,
                                "amount": li.amount,
                            }
                            for li in r.line_items
                        ],
                    }
                    for r in rows
                ]
            if doc_type == "receipt":
                rows = session.execute(
                    select(ReceiptRecord).order_by(ReceiptRecord.id.desc()).limit(limit)
                ).scalars().all()
                return [
                    {
                        "id": r.id,
                        "document_id": r.document_id,
                        "merchant_name": r.merchant_name,
                        "transaction_date": r.transaction_date,
                        "receipt_number": r.receipt_number,
                        "currency": r.currency,
                        "subtotal": r.subtotal,
                        "tax_amount": r.tax_amount,
                        "total_amount": r.total_amount,
                        "payment_method": r.payment_method,
                        "items": r.items_json or [],
                    }
                    for r in rows
                ]
            if doc_type == "identity_document":
                rows = session.execute(
                    select(IdentityDocumentRecord)
                    .order_by(IdentityDocumentRecord.id.desc())
                    .limit(limit)
                ).scalars().all()
                return [
                    {
                        "id": r.id,
                        "document_id": r.document_id,
                        "id_type": r.id_type,
                        "id_number": r.id_number,
                        "full_name": r.full_name,
                        "date_of_birth": r.date_of_birth,
                        "issuing_country": r.issuing_country,
                        "issue_date": r.issue_date,
                        "expiry_date": r.expiry_date,
                    }
                    for r in rows
                ]

            rows = session.execute(
                select(ExtractedGenericRecord)
                .where(ExtractedGenericRecord.doc_type == doc_type)
                .order_by(ExtractedGenericRecord.id.desc())
                .limit(limit)
            ).scalars().all()
            return [
                {
                    "id": r.id,
                    "document_id": r.document_id,
                    "doc_type": r.doc_type,
                    "natural_key": r.natural_key,
                    "payload": r.payload_json,
                }
                for r in rows
            ]

    @staticmethod
    def _serialize_document(row: DocumentRecord) -> dict[str, Any]:
        return {
            "id": row.id,
            "file_name": row.file_name,
            "file_hash": row.file_hash,
            "doc_type": row.doc_type,
            "status": row.status,
            "classification_confidence": row.classification_confidence,
            "extraction_confidence": row.extraction_confidence,
            "ocr_engine": row.ocr_engine,
            "ocr_text": row.ocr_text,
            "extracted_json": row.extracted_json,
            "validation_issues": row.validation_issues_json or [],
            "audit_trail": row.audit_trail_json or [],
            "db_table": row.db_table,
            "db_record_id": row.db_record_id,
            "error_message": row.error_message,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
