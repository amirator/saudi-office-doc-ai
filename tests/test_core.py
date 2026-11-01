import json
from datetime import date
from pathlib import Path
import pytest
from sodai.textnorm import parse_amount, parse_date, norm_digits
from sodai.rules import valid_ksa_vat_number, check_invoice, check_form
from sodai.pipeline import process_text
from sodai.providers.mock import MockProvider
from sodai.synth import generate
from sodai.export import export_all
from sodai.benchmark import run

P = MockProvider()
T = date(2026, 11, 1)


def test_amounts_and_digits():
    assert parse_amount("١٬٢٣٤٫٥٠") == 1234.5
    assert parse_amount("$ 889,20") == 889.2
    assert parse_amount("SAR 12,500.00") == 12500.0
    assert parse_amount("$ 44 364,64") == 44364.64
    assert norm_digits("٢٠٢٦") == "2026"
    assert parse_date("05/07/2026") == "2026-07-05"
    assert parse_date("09/18/2015", prefer_us=True) == "2015-09-18"


def test_vat_number():
    assert valid_ksa_vat_number("300000000000003")
    assert not valid_ksa_vat_number("100000000000003")
    assert not valid_ksa_vat_number("30000000000003")


def _inv(**kw):
    base = dict(currency="SAR", invoice_type="tax_invoice", invoice_number="1", issue_date="2026-01-01", seller_name="x",
                seller_vat_number="300000000000003", buyer_vat_number="300000000000003", total_excl_vat=100.0,
                vat_rate=0.15, vat_total=15.0, total_incl_vat=115.0, line_items=[])
    base.update(kw); return base


def test_vat_rules():
    assert check_invoice(_inv(), T) == []
    assert "vat_math" in check_invoice(_inv(vat_total=5.0, total_incl_vat=105.0), T)
    assert "total_mismatch" in check_invoice(_inv(total_incl_vat=120.0), T)
    assert "future_date" in check_invoice(_inv(issue_date="2027-01-01"), T)
    assert "invalid_seller_vat" in check_invoice(_inv(seller_vat_number="123"), T)
    assert "vat_rate_not_15" in check_invoice(_inv(vat_rate=0.05, vat_total=15.0), T)


def test_form_rule():
    assert "end_before_start" in check_form({"employee_name": "a", "employee_id": "1", "request_date": "2026-01-01",
                                             "start_date": "2026-02-10", "end_date": "2026-02-01"})


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate(d / "synthetic", 6, seed=7)
    return d


def test_arabic_invoice_roundtrip(synth):
    for gtp in (synth / "synthetic").glob("synthetic_invoice_ar_*.gt.json"):
        gt = json.loads(gtp.read_text(encoding="utf-8"))
        r = process_text(gtp.with_name(gtp.name.replace(".gt.json", ".txt")).read_text(encoding="utf-8"), provider=P, today=T)
        assert r.doc_type == "invoice" and r.record["language"] == "ar"
        assert r.record["invoice_number"] == gt["invoice_number"]
        assert abs(r.record["total_incl_vat"] - gt["total_incl_vat"]) < 0.01
        assert set(gt["expected_issues"]) <= set(r.issues)


def test_letter_actions_and_reply(synth):
    f = next((synth / "synthetic").glob("synthetic_letter_ar_*.txt"))
    r = process_text(f.read_text(encoding="utf-8"), provider=P, today=T)
    assert r.doc_type == "letter" and r.record["action_items"]
    assert r.record["route_to"] in {"HR", "Finance", "Procurement", "Legal", "Administration"}


def test_export_and_benchmark(synth, tmp_path):
    rs = [process_text(f.read_text(encoding="utf-8"), str(f), P, today=T) for f in (synth / "synthetic").glob("*.txt")]
    m = export_all(rs, tmp_path)
    assert (tmp_path / "office_tracker.xlsx").exists() and (tmp_path / "invoices.csv").exists()
    assert list((tmp_path / "draft_replies").glob("*_reply.txt"))
    res = run(synth, P, include_public=False)
    assert res["overall_field_accuracy"] > 0.9 and res["classification_accuracy"] == 1.0


def test_openai_provider_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from sodai.providers.openai_gpt4o import OpenAIProvider
    with pytest.raises(RuntimeError):
        OpenAIProvider()


def test_schema_is_strict_compatible():
    """Structured outputs need every property required; Pydantic->OpenAI conversion must not raise."""
    from openai.lib._pydantic import to_strict_json_schema
    from sodai.schemas import SCHEMAS
    for s in SCHEMAS.values():
        js = to_strict_json_schema(s)
        assert js["additionalProperties"] is False
