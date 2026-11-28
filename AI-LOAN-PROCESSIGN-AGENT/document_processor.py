"""Document processing and local OCR extraction for loan applications.

Supports:
- PDF (PyMuPDF text extraction + RapidOCR fallback for scanned PDFs)
- DOCX (python-docx paragraphs and tables)
- Images (PNG, JPG, JPEG via Pillow + RapidOCR)
- Plain text (TXT)

Uses rapidocr-onnxruntime (pure Python, no external Tesseract binary required).
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF
from docx import Document as DocxDocument
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_OCR_ENGINE = None


def _get_ocr_engine():
    """Lazy-load RapidOCR engine so startup stays fast until OCR is needed."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run local RapidOCR on raw image bytes and return extracted text."""
    import numpy as np

    engine = _get_ocr_engine()
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        arr = np.array(rgb)

    result, _ = engine(arr)
    if not result:
        return ""
    lines = [item[1].strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines)


def extract_text_from_pdf_bytes(data: bytes) -> tuple[str, bool]:
    """Extract text from PDF bytes; uses RapidOCR on pages with little/no embedded text.

    Returns:
        (extracted_text, ocr_used)
    """
    ocr_used = False
    pages_text: list[str] = []

    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = page.get_text("text").strip()
            if len(text) < 20:
                # Likely a scanned page — render to PNG and run local OCR
                pix = page.get_pixmap(dpi=200)
                ocr_text = _ocr_image_bytes(pix.tobytes("png")).strip()
                if ocr_text:
                    pages_text.append(ocr_text)
                    ocr_used = True
                elif text:
                    pages_text.append(text)
            else:
                pages_text.append(text)

    return "\n\n".join(pages_text).strip(), ocr_used


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract text from DOCX paragraphs and tables."""
    doc = DocxDocument(io.BytesIO(data))
    parts: list[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n".join(parts).strip()


def extract_text_from_image_bytes(data: bytes) -> str:
    """Extract text from PNG/JPG/JPEG image bytes using Pillow + RapidOCR."""
    return _ocr_image_bytes(data).strip()


def extract_text_from_bytes(data: bytes, filename: str) -> tuple[str, str, bool]:
    """Detect file type from filename and extract text.

    Returns:
        (text, file_type, ocr_used)
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text, ocr_used = extract_text_from_pdf_bytes(data)
        return text, "pdf", ocr_used
    if ext == ".docx":
        return extract_text_from_docx_bytes(data), "docx", False
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}:
        return extract_text_from_image_bytes(data), ext.lstrip("."), True
    if ext in {".txt", ".md", ".csv"}:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
        return text.strip(), ext.lstrip("."), False

    raise ValueError(f"Unsupported document format: '{ext}'. Supported: PDF, DOCX, PNG, JPG, JPEG, TXT.")


def extract_text_from_file(path: str | Path) -> tuple[str, str, bool]:
    """Read a local file and extract text."""
    file_path = Path(path)
    return extract_text_from_bytes(file_path.read_bytes(), file_path.name)


# ─── Structured Extraction ───────────────────────────────────────────

class ExtractedFields(BaseModel):
    """Structured loan fields extracted from uploaded documents."""
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    ssn_last4: str | None = None
    annual_income: float | None = None
    monthly_income: float | None = None
    employment_status: str | None = None
    employer_name: str | None = None
    years_employed: float | None = None
    existing_monthly_debt: float | None = None
    existing_total_debt: float | None = None
    loan_amount: float | None = None
    term_months: int | None = None
    loan_purpose: str | None = None
    property_value: float | None = None
    credit_score: int | None = None


class ProcessedDocument(BaseModel):
    """Full result of processing an uploaded loan document."""
    filename: str
    file_type: str
    raw_text: str
    ocr_used: bool = False
    extracted_fields: ExtractedFields = Field(default_factory=ExtractedFields)
    missing_fields: list[str] = Field(default_factory=list)
    detected_doc_types: list[str] = Field(default_factory=list)


REQUIRED_EXTRACTION_FIELDS = [
    "name",
    "annual_income",
    "employment_status",
    "loan_amount",
    "term_months",
    "loan_purpose",
]


def _parse_money(raw: str) -> float | None:
    """Parse a currency string like '$85,000.00' or '85000' into float."""
    cleaned = re.sub(r"[,$\s]", "", raw)
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_purpose(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "home": "home_purchase",
        "mortgage": "home_purchase",
        "home_purchase": "home_purchase",
        "house": "home_purchase",
        "refinance": "refinance",
        "auto": "auto",
        "car": "auto",
        "vehicle": "auto",
        "personal": "personal",
        "business": "business",
        "commercial": "business",
        "education": "education",
        "student": "education",
        "debt_consolidation": "debt_consolidation",
        "consolidation": "debt_consolidation",
    }
    for key, target in mapping.items():
        if key in val:
            return target
    return None


def _normalize_employment(raw: str | None) -> str | None:
    if not raw:
        return None
    val = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if "unemployed" in val or "not_employed" in val:
        return "unemployed"
    if "self" in val:
        return "self_employed"
    if "retire" in val:
        return "retired"
    if "employ" in val or "full_time" in val or "part_time" in val:
        return "employed"
    return None


def _detect_document_types(text: str) -> list[str]:
    lower = text.lower()
    patterns = {
        "pay_stubs_3mo": ["pay stub", "paystub", "payslip", "earnings statement"],
        "tax_returns_2y": ["tax return", "1040", "w-2", "w2", "irs"],
        "bank_statements_3mo": ["bank statement", "checking account", "savings account", "account balance"],
        "employment_verification": ["employment verification", "employer", "years employed", "hire date"],
        "photo_id": ["driver's license", "drivers license", "passport", "photo id", "national id"],
        "property_appraisal": ["property appraisal", "property value", "appraisal"],
    }
    detected = [doc_type for doc_type, kws in patterns.items() if any(kw in lower for kw in kws)]
    return detected


def detect_missing_fields(fields: ExtractedFields) -> list[str]:
    """Identify required loan application fields missing from extracted data."""
    missing: list[str] = []
    for field_name in REQUIRED_EXTRACTION_FIELDS:
        val = getattr(fields, field_name, None)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(field_name)
    return missing


def extract_fields_regex(text: str) -> ExtractedFields:
    """Deterministic regex/heuristic extraction from document text."""
    fields = ExtractedFields()

    # Name
    m = re.search(r"(?:Applicant\s*Name|Full\s*Name|Borrower\s*Name|Name)\s*[:\-]\s*([A-Za-z][A-Za-z\s\.\-']{1,60})", text, re.IGNORECASE)
    if m:
        fields.name = m.group(1).splitlines()[0].strip()

    # Email
    m = re.search(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})", text)
    if m:
        fields.email = m.group(1).strip()

    # Phone
    m = re.search(r"(?:Phone|Tel|Mobile)\s*[:\-]\s*([+\d\(\)\-\s]{7,20})", text, re.IGNORECASE)
    if m:
        fields.phone = m.group(1).splitlines()[0].strip()

    # SSN Last 4
    m = re.search(r"(?:SSN(?:\s*Last\s*4)?|Last\s*4\s*SSN)\s*[:\-]?\s*(?:xxx-xx-|\*{3}-\*{2}-)?(\d{4})", text, re.IGNORECASE)
    if m:
        fields.ssn_last4 = m.group(1)

    # Annual Income
    m = re.search(r"(?:Annual\s*Income|Yearly\s*Income|Gross\s*Annual\s*Income)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.annual_income = _parse_money(m.group(1))

    # Monthly Income
    m = re.search(r"(?:Monthly\s*Income|Gross\s*Monthly\s*Income)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.monthly_income = _parse_money(m.group(1))
        if fields.annual_income is None and fields.monthly_income is not None:
            fields.annual_income = round(fields.monthly_income * 12, 2)

    # Employment Status
    m = re.search(r"(?:Employment\s*Status|Employment)\s*[:\-]\s*([A-Za-z_\-\s]{3,30})", text, re.IGNORECASE)
    if m:
        fields.employment_status = _normalize_employment(m.group(1).splitlines()[0])

    # Employer Name
    m = re.search(r"(?:Employer(?:\s*Name)?|Company)\s*[:\-]\s*([A-Za-z0-9][A-Za-z0-9\s\.,&\-\']{1,60})", text, re.IGNORECASE)
    if m:
        fields.employer_name = m.group(1).splitlines()[0].strip()

    # Years Employed
    m = re.search(r"(?:Years\s*Employed|Employment\s*Duration|Tenure)\s*[:\-]\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        fields.years_employed = float(m.group(1))

    # Existing Monthly Debt
    m = re.search(r"(?:Existing\s*Monthly\s*Debt|Monthly\s*Debt(?:\s*Payments)?|Monthly\s*Obligations)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.existing_monthly_debt = _parse_money(m.group(1))

    # Existing Total Debt
    m = re.search(r"(?:Existing\s*Total\s*Debt|Total\s*Debt|Existing\s*Debt)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.existing_total_debt = _parse_money(m.group(1))

    # Loan Amount
    m = re.search(r"(?:Requested\s*Loan\s*Amount|Loan\s*Amount|Amount\s*Requested)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.loan_amount = _parse_money(m.group(1))

    # Loan Term / Duration
    m = re.search(r"(?:Loan\s*Term|Loan\s*Duration|Term)\s*[:\-]\s*(\d+)\s*(months?|years?|mo|yr)?", text, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        unit = (m.group(2) or "months").lower()
        fields.term_months = num * 12 if unit.startswith("y") else num

    # Loan Purpose
    m = re.search(r"(?:Loan\s*Purpose|Purpose)\s*[:\-]\s*([A-Za-z_\-\s]{3,40})", text, re.IGNORECASE)
    if m:
        fields.loan_purpose = _normalize_purpose(m.group(1).splitlines()[0])

    # Property Value
    m = re.search(r"(?:Property\s*Value|Collateral\s*Value|Home\s*Value)\s*[:\-]\s*\$?\s*([\d,]+(?:\.\d{1,2})?)", text, re.IGNORECASE)
    if m:
        fields.property_value = _parse_money(m.group(1))

    # Credit Score
    m = re.search(r"(?:Credit\s*Score|FICO\s*Score)\s*[:\-]\s*(\d{3})", text, re.IGNORECASE)
    if m:
        score = int(m.group(1))
        if 300 <= score <= 850:
            fields.credit_score = score

    return fields


def extract_application_fields(
    text: str,
    use_llm: bool = False,
    llm_provider: str = "ollama",
) -> ExtractedFields:
    """Extract structured fields using regex, optionally enriched by local LLM."""
    fields = extract_fields_regex(text)

    if use_llm and text.strip():
        from llm_provider import invoke_structured_json
        from prompts import DOCUMENT_EXTRACTION_PROMPT

        llm_data, used = invoke_structured_json(
            DOCUMENT_EXTRACTION_PROMPT,
            {"document_text": text[:6000]},
            preferred_provider=llm_provider,
            fallback_fn=lambda: {},
        )
        if used and isinstance(llm_data, dict):
            current = fields.model_dump()
            for key, val in llm_data.items():
                if key in current and current[key] is None and val is not None:
                    if key == "loan_purpose":
                        val = _normalize_purpose(str(val))
                    elif key == "employment_status":
                        val = _normalize_employment(str(val))
                    current[key] = val
            if current.get("annual_income") is None and current.get("monthly_income") is not None:
                current["annual_income"] = round(float(current["monthly_income"]) * 12, 2)
            fields = ExtractedFields(**current)

    return fields


def process_uploaded_document(
    data_or_path: bytes | str | Path,
    filename: str | None = None,
    use_llm: bool = False,
    llm_provider: str = "ollama",
) -> ProcessedDocument:
    """Process an uploaded document (bytes or path) and return extracted metadata."""
    if isinstance(data_or_path, (str, Path)):
        path = Path(data_or_path)
        fname = filename or path.name
        text, file_type, ocr_used = extract_text_from_file(path)
    else:
        if not filename:
            raise ValueError("filename is required when passing raw bytes")
        fname = filename
        text, file_type, ocr_used = extract_text_from_bytes(data_or_path, fname)

    fields = extract_application_fields(text, use_llm=use_llm, llm_provider=llm_provider)
    missing = detect_missing_fields(fields)
    detected = _detect_document_types(text)

    return ProcessedDocument(
        filename=fname,
        file_type=file_type,
        raw_text=text,
        ocr_used=ocr_used,
        extracted_fields=fields,
        missing_fields=missing,
        detected_doc_types=detected,
    )
