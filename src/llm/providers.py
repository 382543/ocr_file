"""Concrete Gemini, OpenAI, Ollama, and deterministic offline LLM providers."""

from __future__ import annotations

import base64
import io
import re
from typing import TYPE_CHECKING, Any

import httpx
from PIL import Image

from src.llm.base import BaseVisionLLM, extract_json_object

if TYPE_CHECKING:
    from src.config import Settings


class GeminiVisionProvider(BaseVisionLLM):
    """Google Gemini Vision provider using google-generativeai."""

    name = "gemini"

    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self._genai = genai
        self.model_name = model_name

    def supports_vision(self) -> bool:
        return True

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        model = self._genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=system_prompt,
            generation_config={"response_mime_type": "application/json", "temperature": 0.1},
        )
        parts: list[Any] = [prompt]
        for img_bytes in (images_png or [])[:5]:
            parts.append(Image.open(io.BytesIO(img_bytes)))
        response = model.generate_content(parts)
        return extract_json_object(response.text or "{}")


class OpenAIVisionProvider(BaseVisionLLM):
    """OpenAI / OpenAI-compatible Vision LM provider (GPT-4o, vLLM, LM Studio)."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url or None)
        self.model_name = model_name

    def supports_vision(self) -> bool:
        return True

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img_bytes in (images_png or [])[:5]:
            b64 = base64.b64encode(img_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        messages.append({"role": "user", "content": content})

        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or "{}"
        return extract_json_object(text)


class OllamaVisionProvider(BaseVisionLLM):
    """Local Ollama Vision LM provider (e.g., qwen2.5vl:7b, llama3.2-vision)."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5vl:7b",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def supports_vision(self) -> bool:
        return True

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images_png:
            user_msg["images"] = [
                base64.b64encode(b).decode("ascii") for b in images_png[:5]
            ]
        messages.append(user_msg)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return extract_json_object(data.get("message", {}).get("content", "{}"))


class HeuristicFallbackLLM(BaseVisionLLM):
    """Deterministic offline rule/regex backend used when no LLM API key is configured."""

    name = "heuristic"

    def supports_vision(self) -> bool:
        return False

    def generate_json(
        self,
        prompt: str,
        *,
        images_png: list[bytes] | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        task_hint = (system_prompt or "") + "\n" + prompt
        if "CLASSIFY_DOCUMENT" in task_hint:
            return self._classify_from_prompt(prompt)
        if "EXTRACT_FIELDS" in task_hint:
            return self._extract_from_prompt(prompt)
        if "BUILD_WORKFLOW" in task_hint:
            return self._build_workflow_from_prompt(prompt)
        return {}

    @staticmethod
    def _extract_ocr_block(prompt: str) -> str:
        match = re.search(
            r"--- OCR TEXT ---\s*(.*?)\s*--- END OCR TEXT ---",
            prompt,
            flags=re.DOTALL,
        )
        return match.group(1).strip() if match else prompt

    def _classify_from_prompt(self, prompt: str) -> dict[str, Any]:
        ocr_text = self._extract_ocr_block(prompt).lower()
        candidates_section = re.search(
            r"--- CANDIDATE WORKFLOWS ---\s*(.*?)\s*--- END CANDIDATE WORKFLOWS ---",
            prompt,
            flags=re.DOTALL,
        )
        scores: dict[str, float] = {}
        if candidates_section:
            for line in candidates_section.group(1).splitlines():
                if ":" not in line:
                    continue
                doc_type, rest = line.split(":", 1)
                doc_type = doc_type.strip()
                kw_match = re.search(r"keywords=\[(.*?)\]", rest)
                keywords = (
                    [k.strip().lower() for k in kw_match.group(1).split(",") if k.strip()]
                    if kw_match
                    else []
                )
                hits = sum(1 for kw in keywords if kw in ocr_text)
                scores[doc_type] = round(min(0.98, 0.25 + 0.2 * hits), 3) if hits else 0.1

        if not scores:
            return {
                "doc_type": "unknown",
                "confidence": 0.2,
                "reasoning": "No candidate workflows matched.",
                "candidate_scores": {},
            }

        best_type = max(scores, key=lambda k: scores[k])
        best_score = scores[best_type]
        if best_score < 0.4:
            best_type = "unknown"
        return {
            "doc_type": best_type,
            "confidence": best_score,
            "reasoning": f"Heuristic keyword score match ({best_score}) from OCR text.",
            "candidate_scores": scores,
        }

    def _extract_from_prompt(self, prompt: str) -> dict[str, Any]:
        ocr_text = self._extract_ocr_block(prompt)
        doc_type_match = re.search(r"DOCUMENT_TYPE:\s*(\S+)", prompt)
        doc_type = doc_type_match.group(1) if doc_type_match else "unknown"

        data: dict[str, Any] = {}
        confidences: dict[str, float] = {}

        def grab(pattern: str, flags: int = re.IGNORECASE) -> str | None:
            m = re.search(pattern, ocr_text, flags)
            return m.group(1).strip() if m else None

        def parse_money(val: str | None) -> float | None:
            if not val:
                return None
            cleaned = re.sub(r"[^\d.\-]", "", val)
            try:
                return float(cleaned)
            except ValueError:
                return None

        currency = "USD"
        if "€" in ocr_text or "EUR" in ocr_text:
            currency = "EUR"
        elif "₹" in ocr_text or "INR" in ocr_text:
            currency = "INR"
        elif "£" in ocr_text or "GBP" in ocr_text:
            currency = "GBP"

        currency_prefix = r"(?:USD|EUR|INR|GBP|Rs\.?|[\$€£₹])?\s*"

        if doc_type == "invoice":
            data["invoice_number"] = grab(r"\binvoice\s*(?:no\.?|number|#)?\s*[:\-]?\s*([A-Z0-9\-/]+)")
            data["vendor_name"] = grab(r"\b(?:vendor|from|supplier)\s*[:\-]\s*(.+)") or (
                ocr_text.splitlines()[0].strip() if ocr_text.splitlines() else None
            )
            data["customer_name"] = grab(r"\b(?:bill\s*to|customer)\s*[:\-]\s*(.+)")
            data["issue_date"] = grab(r"\b(?:issue\s*date|date)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["due_date"] = grab(r"\bdue\s*date\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["currency"] = currency
            data["subtotal"] = parse_money(grab(rf"\bsubtotal\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["tax_amount"] = parse_money(grab(rf"\btax(?:\s*amount)?\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["total_amount"] = parse_money(grab(rf"\b(?:grand\s*)?total(?:\s*due)?\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["line_items"] = []
        elif doc_type == "receipt":
            data["merchant_name"] = grab(r"\b(?:merchant|store)\s*[:\-]\s*(.+)") or (
                ocr_text.splitlines()[0].strip() if ocr_text.splitlines() else None
            )
            data["transaction_date"] = grab(r"\b(?:date|transaction\s*date)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2})")
            data["receipt_number"] = grab(r"\b(?:receipt|txn)\s*(?:no\.?|#)?\s*[:\-]?\s*([A-Z0-9\-]+)")
            data["currency"] = currency
            data["subtotal"] = parse_money(grab(rf"\bsubtotal\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["tax_amount"] = parse_money(grab(rf"\btax\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["total_amount"] = parse_money(grab(rf"\btotal\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["payment_method"] = grab(r"\b(?:payment(?:\s*method)?|paid\s*via)\s*[:\-]\s*([A-Z0-9 ]+)")
            data["items"] = []
        elif doc_type == "identity_document":
            lower = ocr_text.lower()
            if "passport" in lower:
                data["id_type"] = "passport"
            elif "driver" in lower or "driving" in lower:
                data["id_type"] = "driver_license"
            else:
                data["id_type"] = "national_id"
            data["id_number"] = grab(r"(?:id|document|passport|license)\s*(?:no\.?|number|#)\s*[:\-]?\s*([A-Z0-9\-]+)")
            data["full_name"] = grab(r"(?:full\s*name|name)\s*[:\-]\s*(.+)")
            data["date_of_birth"] = grab(r"(?:date\s*of\s*birth|dob)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["issuing_country"] = grab(r"(?:country|nationality|issuing\s*country)\s*[:\-]\s*([A-Z]{2,})")
            data["issue_date"] = grab(r"issue\s*date\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["expiry_date"] = grab(r"(?:expiry|expiration)\s*date\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
        elif doc_type == "resume":
            lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
            data["full_name"] = grab(r"\b(?:full\s*name|name)\s*[:\-]\s*(.+)") or (
                lines[0] if lines else None
            )
            data["email"] = grab(r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)")
            data["phone"] = grab(r"(?:phone|mobile|tel|contact)\s*[:\-]?\s*(\+?[0-9][0-9\-\s()]{7,18})")
            data["location"] = grab(r"\b(?:location|address|city)\s*[:\-]\s*(.+)")
            data["current_role"] = grab(r"\b(?:role|title|designation|position)\s*[:\-]\s*(.+)")
            exp_raw = grab(r"\b(\d+(?:\.\d+)?)\+?\s*years?\s*(?:of\s*)?experience")
            data["total_experience_years"] = float(exp_raw) if exp_raw else None
            skills_raw = grab(r"\bskills?\s*[:\-]\s*(.+)")
            data["skills"] = (
                [s.strip() for s in re.split(r"[,;|]", skills_raw) if s.strip()]
                if skills_raw
                else []
            )
            data["summary"] = grab(r"\bsummary\s*[:\-]\s*(.+)") or (
                " ".join(lines[:3])[:240] if lines else None
            )
        elif doc_type == "rent_bill":
            data["bill_number"] = grab(r"\b(?:bill|receipt|invoice)\s*(?:no\.?|number|#)?\s*[:\-]\s*([A-Z0-9\-/]+)")
            data["landlord_name"] = grab(r"\b(?:landlord|owner|provider|from)\s*[:\-]\s*(.+)")
            data["tenant_name"] = grab(r"\b(?:tenant|resident|bill\s*to|name)\s*[:\-]\s*(.+)")
            data["property_address"] = grab(r"\b(?:property\s*address|address|flat|apartment)\s*[:\-]\s*(.+)")
            data["billing_period"] = grab(r"\b(?:billing\s*period|period|month)\s*[:\-]\s*(.+)")
            data["issue_date"] = grab(r"\b(?:issue\s*date|date)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["due_date"] = grab(r"\bdue\s*date\s*[:\-]\s*(\d{4}-\d{2}-\d{2})")
            data["currency"] = currency
            data["rent_amount"] = parse_money(grab(rf"\b(?:base\s*)?(?:monthly\s*)?rent(?:\s*amount)?\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["utility_charges"] = parse_money(grab(rf"\b(?:utility|maintenance|electricity|water)(?:\s*charges)?\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
            data["total_amount"] = parse_money(grab(rf"\b(?:grand\s*)?total(?:\s*(?:due|payable|amount))?\s*[:\s]\s*{currency_prefix}([\d,]+(?:\.\d{{1,2}})?)"))
        elif doc_type == "general_document":
            lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
            kv_pairs: dict[str, str] = {}
            for ln in lines:
                m = re.match(r"^([A-Za-z][A-Za-z0-9 _/]{1,40})\s*[:\-]\s*(.+)$", ln)
                if m:
                    key = re.sub(r"[^a-z0-9]+", "_", m.group(1).strip().lower()).strip("_")
                    if key and key not in kv_pairs:
                        kv_pairs[key] = m.group(2).strip()
            dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", ocr_text)
            amounts = re.findall(r"[\$€£₹]\s*[\d,]+(?:\.\d{1,2})?", ocr_text)
            data["detected_category"] = "general_document"
            data["title"] = kv_pairs.get("title") or (lines[0][:120] if lines else "Untitled Document")
            if dates:
                data["document_date"] = dates[0]
            data["amounts"] = amounts
            data["key_fields"] = kv_pairs
            data["summary"] = " | ".join(lines[:4])[:300] if lines else "Empty document"
        else:
            # Generic key: value line extractor for custom workflows
            field_names = re.findall(r"-\s+([a-zA-Z0-9_]+)\s*\(", prompt)
            for fname in field_names:
                label = fname.replace("_", r"[\s_]+")
                data[fname] = grab(rf"{label}\s*[:\-]\s*(.+)")

        # Drop None keys except lists
        cleaned = {k: v for k, v in data.items() if v is not None}
        for k in cleaned:
            confidences[k] = 0.85

        overall = round(min(0.92, 0.5 + 0.08 * len(cleaned)), 3) if cleaned else 0.1
        return {
            "data": cleaned,
            "field_confidences": confidences,
            "overall_confidence": overall,
        }

    def _build_workflow_from_prompt(self, prompt: str) -> dict[str, Any]:
        name_match = re.search(r"WORKFLOW_NAME:\s*(\S+)", prompt)
        desc_match = re.search(r"DESCRIPTION:\s*(.+)", prompt)
        doc_type = (name_match.group(1) if name_match else "custom_doc").lower().replace(" ", "_")
        description = desc_match.group(1).strip() if desc_match else "Custom digitized document"
        return {
            "doc_type": doc_type,
            "display_name": doc_type.replace("_", " ").title(),
            "description": description,
            "keywords": [doc_type.replace("_", " "), "document", "reference"],
            "target_table": "extracted_records",
            "upsert_key": ["reference_number"],
            "min_confidence": 0.65,
            "extraction_instructions": f"Extract structured fields for {doc_type}.",
            "fields": [
                {
                    "name": "reference_number",
                    "field_type": "string",
                    "required": True,
                    "description": "Primary document reference identifier",
                },
                {
                    "name": "document_date",
                    "field_type": "date",
                    "required": False,
                    "description": "Document date in YYYY-MM-DD format",
                },
                {
                    "name": "party_name",
                    "field_type": "string",
                    "required": False,
                    "description": "Primary organization or person named on document",
                },
                {
                    "name": "summary",
                    "field_type": "string",
                    "required": False,
                    "description": "Concise summary of key contents",
                },
            ],
            "validation_rules": [],
        }


def build_llm_provider(settings: Settings) -> BaseVisionLLM:
    """Instantiate the configured Vision LM / LLM provider with safe fallback."""
    choice = settings.llm_provider
    if choice == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY.")
        return GeminiVisionProvider(settings.gemini_api_key, settings.gemini_model)

    if choice == "openai":
        if not settings.openai_api_key and not settings.openai_base_url:
            raise ValueError("LLM_PROVIDER=openai requires OPENAI_API_KEY or OPENAI_BASE_URL.")
        return OpenAIVisionProvider(
            api_key=settings.openai_api_key or "local-key",
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
        )

    if choice == "ollama":
        return OllamaVisionProvider(settings.ollama_base_url, settings.ollama_model)

    if choice == "heuristic":
        return HeuristicFallbackLLM()

    # auto mode
    if settings.gemini_api_key:
        return GeminiVisionProvider(settings.gemini_api_key, settings.gemini_model)
    if settings.openai_api_key or settings.openai_base_url:
        return OpenAIVisionProvider(
            api_key=settings.openai_api_key or "local-key",
            model_name=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    return HeuristicFallbackLLM()
