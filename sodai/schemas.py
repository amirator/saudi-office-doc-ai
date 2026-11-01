"""Pydantic schemas. The same models are sent to GPT-4o as a strict JSON schema
(structured outputs) and used to validate every backend's output."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

DocType = Literal["invoice", "letter", "form"]


class FieldConfidence(BaseModel):
    field: str
    confidence: float = Field(ge=0, le=1)


class LineItem(BaseModel):
    description: str
    quantity: Optional[float]
    unit_price: Optional[float]
    net_amount: Optional[float]
    vat_rate: Optional[float] = Field(description="VAT rate as a fraction, e.g. 0.15")
    vat_amount: Optional[float]
    gross_amount: Optional[float]


class InvoiceExtraction(BaseModel):
    """ZATCA-style tax invoice fields (KSA e-invoicing, Phase 1 data elements)."""
    language: Literal["ar", "en"]
    invoice_type: Optional[Literal["tax_invoice", "simplified_tax_invoice", "other"]]
    invoice_number: Optional[str]
    issue_date: Optional[str] = Field(description="ISO 8601 date YYYY-MM-DD")
    seller_name: Optional[str]
    seller_vat_number: Optional[str] = Field(description="Seller VAT/tax ID exactly as printed")
    buyer_name: Optional[str]
    buyer_vat_number: Optional[str]
    iban: Optional[str]
    currency: Optional[str] = Field(description="ISO 4217 code, e.g. SAR, USD")
    line_items: list[LineItem]
    total_excl_vat: Optional[float]
    vat_rate: Optional[float] = Field(description="Headline VAT rate as fraction, e.g. 0.15")
    vat_total: Optional[float]
    total_incl_vat: Optional[float]
    confidences: list[FieldConfidence]

    @field_validator("seller_vat_number", "buyer_vat_number", "invoice_number", "iban")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class ActionItem(BaseModel):
    action: str
    owner: Optional[str]
    deadline: Optional[str] = Field(description="ISO 8601 date or null")


class LetterExtraction(BaseModel):
    language: Literal["ar", "en"]
    reference: Optional[str]
    letter_date: Optional[str] = Field(description="ISO 8601 date YYYY-MM-DD")
    sender: Optional[str]
    sender_organization: Optional[str]
    recipient: Optional[str]
    subject: Optional[str]
    summary: str = Field(description="1-2 sentence summary in the letter's language")
    action_items: list[ActionItem]
    route_to: Literal["HR", "Finance", "Procurement", "Legal", "Administration", "Executive Office"]
    priority: Literal["normal", "urgent"]
    confidences: list[FieldConfidence]


class FormField(BaseModel):
    name: str
    value: Optional[str]


class FormExtraction(BaseModel):
    language: Literal["ar", "en"]
    form_type: Literal["leave_request", "iqama_renewal", "purchase_request", "other"]
    employee_name: Optional[str]
    employee_id: Optional[str]
    department: Optional[str]
    request_date: Optional[str] = Field(description="ISO 8601 date")
    start_date: Optional[str]
    end_date: Optional[str]
    amount: Optional[float]
    approver: Optional[str]
    other_fields: list[FormField]
    confidences: list[FieldConfidence]


SCHEMAS = {"invoice": InvoiceExtraction, "letter": LetterExtraction, "form": FormExtraction}
