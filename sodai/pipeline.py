"""extract -> validate (Pydantic) -> rule checks -> confidence flags -> review queue."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from pydantic import ValidationError
from .classify import classify
from .providers import Provider, get_provider
from .rules import CHECKS
from .schemas import SCHEMAS

CONFIDENCE_THRESHOLD = 0.80
KEY_FIELDS = {
    "invoice": ["invoice_number", "issue_date", "seller_name", "seller_vat_number", "total_excl_vat", "vat_total", "total_incl_vat"],
    "letter": ["letter_date", "sender", "subject", "route_to"],
    "form": ["employee_name", "employee_id", "request_date"],
}


@dataclass
class Result:
    source: str
    doc_type: str
    provider: str
    record: dict | None
    issues: list[str] = field(default_factory=list)
    low_confidence: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def needs_review(self) -> bool:
        return bool(self.issues or self.low_confidence or self.record is None)


def process_text(text: str, source: str = "<text>", provider: Provider | None = None,
                 doc_type: str | None = None, today: date | None = None) -> Result:
    provider = provider or get_provider()
    t0 = time.perf_counter()
    dt = doc_type or classify(text)
    schema = SCHEMAS[dt]
    try:
        raw = provider.extract(dt, text, schema)
        rec = schema.model_validate(raw).model_dump()
    except ValidationError as e:
        return Result(source, dt, provider.name, None, [f"schema_error:{x['loc']}" for x in e.errors()],
                      seconds=time.perf_counter() - t0)
    issues = CHECKS[dt](rec, today)
    conf = {c["field"]: c["confidence"] for c in rec.get("confidences", [])}
    low = [f for f in KEY_FIELDS[dt] if conf.get(f, 0.0) < CONFIDENCE_THRESHOLD]
    return Result(source, dt, provider.name, rec, issues, low, time.perf_counter() - t0)


def process_file(path: Path, provider: Provider | None = None, today: date | None = None) -> Result:
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        from .ocr import ocr_image
        text = ocr_image(path)
    else:
        text = path.read_text(encoding="utf-8")
    return process_text(text, str(path), provider, today=today)
