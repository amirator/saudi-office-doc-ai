"""Fast tests for the receipt evaluation (no model, no images, no network)."""
import json, random
import pytest
from sodai import splits
from sodai.receipts import (norm_date, norm_vendor, amount, arithmetic_issue, grounded, process_receipt,
                            ReceiptExtraction, check_receipt)
from sodai.receipt_metrics import field_scores, bootstrap_ci, paired_diff_ci, precision_recall, make_mutation, format_like
from sodai.providers.receipt_rules import RulesProvider


# ------------------------------------------------------------- leakage guard
def test_split_lock_hashes_match():
    assert all(splits.lock_ok().values()), splits.lock_ok()


def test_dev_and_test_disjoint():
    assert splits.dev_ids() and splits.test_ids()
    assert not (splits.dev_ids() & splits.test_ids())


def test_assert_dev_only_raises_on_test_ids():
    some_test = sorted(splits.test_ids())[:3]
    with pytest.raises(splits.LeakageError):
        splits.assert_dev_only(some_test)
    with pytest.raises(splits.LeakageError):
        splits.assert_dev_only(["cord-valid-0", "cord-test-5"])
    splits.assert_dev_only(sorted(splits.dev_ids())[:5])  # dev ids pass


def test_assert_dev_only_rejects_unfrozen_ids():
    with pytest.raises(splits.LeakageError):
        splits.assert_dev_only(["sroie-train-NOT-IN-DEV-LIST"])


def test_tuning_runner_refuses_test_sets():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("tune_dev", pathlib.Path(splits.ROOT, "scripts", "tune_dev.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name in ("cord_test", "sroie_test", "coru_ar40", "cord_test_mut"):
        with pytest.raises(SystemExit):
            m.dev_docs(name)


def test_tuning_log_never_mentions_test_sets():
    log = splits.ROOT / "eval" / "TUNING_LOG.md"
    if log.exists():
        body = log.read_text(encoding="utf-8")
        for bad in ("cord_test", "sroie_test", "coru_ar40"):
            assert f"| {bad} |" not in body


def test_coru_labels_are_test_candidates_and_balanced():
    import csv
    rows = list(csv.DictReader(open(splits.ROOT / "eval/labels/coru_ar40_labels.csv", encoding="utf-8")))
    cands = json.loads((splits.SPLITS / "coru_ar_candidates.json").read_text())["candidates"]
    assert len(rows) == 40
    assert {r["script"] for r in rows} == {"arabic", "latin_mixed"}
    assert sum(r["script"] == "arabic" for r in rows) == 20
    for r in rows:
        assert cands[int(r["order"])] == r["image_file"]  # order = 0-based index in the frozen list
    orders = [int(r["order"]) for r in rows]
    assert orders == sorted(orders)


# ------------------------------------------------------------- normalisation
@pytest.mark.parametrize("s,iso", [("25/12/2018", "2018-12-25"), ("10/25/21", "2021-10-25"), ("2022/09/15", "2022-09-15"),
                                   ("12 August, 2022", "2022-08-12"), ("Nov 15, 22", "2022-11-15"), ("02/JAN/2017", "2017-01-02"),
                                   ("23/03/20183:13:19", "2018-03-23"), ("٢٤/١٢/٢٠٢٢", "2022-12-24"), ("garbage", None), ("31/31/2020", None)])
def test_norm_date(s, iso):
    assert norm_date(s) == iso


def test_norm_vendor():
    assert norm_vendor("SYARIKAT PERNIAGAAN GIN KEE") == norm_vendor("SYARIKATPERNIAGAANGINKEE")
    assert norm_vendor("GARDENIA BAKERIES (KL) SDN BHD") == norm_vendor("GARDENIABAKERIES(KL)SDNBHD(139386X)")
    assert norm_vendor("أولاد رجب") == norm_vendor("اولاد رجب")
    assert norm_vendor("TESCO") == "tesco"


def test_amount_styles():
    assert amount("45,500", "idr") == 45500 and amount("Rp. 35.000", "idr") == 35000 and amount("154 000", "idr") == 154000
    assert amount("-2,045", "idr") == -2045
    assert amount("1,135.00") == 1135.0 and amount("RM7.70") == 7.7 and amount("٤٦٫٥٤") == 46.54


# ------------------------------------------------------------- arithmetic rule
def test_arithmetic_rule():
    ok = {"subtotal": "17,272", "tax": "1,727", "total": "18,999"}
    assert arithmetic_issue(ok, "idr") is None
    assert arithmetic_issue({"subtotal": "18181", "tax": "1818", "total": "20000"}, "idr") is None  # rounding within 0.5%
    assert arithmetic_issue({"subtotal": "100,000", "discount": "-10,000", "total": "90,000"}, "idr") is None
    assert arithmetic_issue({"subtotal": "40,000", "tax": "4,000", "total": "40,000"}, "idr") is None  # tax-inclusive form
    assert arithmetic_issue({**ok, "total": "20,899"}, "idr") == "total_mismatch"
    assert arithmetic_issue({"total": "1"}, "idr") is None  # not checkable


def test_mutation_breaks_identity_and_is_seeded():
    text = "Coffee 17,272\nSUBTOTAL 17,272\nTAX 1,727\nTOTAL 18,999\nCASH 20,000"
    arith = {"subtotal": "17,272", "tax": "1,727", "total": "18,999"}
    a = make_mutation(text, arith, "total_up", random.Random(1))
    b = make_mutation(text, arith, "total_up", random.Random(1))
    assert a == b and "18,999" not in a[0]
    mutated = {**arith, "total": a[1]["to"]}
    assert arithmetic_issue(mutated, "idr") == "total_mismatch"
    s = make_mutation(text, arith, "subtotal_down", random.Random(2))
    assert "17,272" not in s[0] and s[0].count(s[1]["to"]) == 2
    assert make_mutation(text, {"total": "18,999"}, "total_up", random.Random(1)) is None
    assert format_like("45.500", 50050) == "50.050"


# ------------------------------------------------------------- grounding / review decision
class StubLLM:
    """Stands in for the local model in CI: returns a fixed record."""
    name = "stub"

    def __init__(self, rec):
        self.rec = rec

    def extract(self, doc_type, text, schema):
        return {k: self.rec.get(k) for k in schema.model_fields}


class Broken:
    name = "broken"

    def extract(self, *a):
        return {"vendor": 3}


TEXT = "KEDAI ABC SDN BHD\nDate: 25/12/2018\nSUBTOTAL 10.00\nTAX 0.60\nTOTAL 10.60\nCASH 20.00"


def test_process_receipt_clean_and_flags():
    r = process_receipt(TEXT, StubLLM({"vendor": "KEDAI ABC SDN BHD", "date": "25/12/2018", "subtotal": "10.00", "tax": "0.60", "total": "10.60"}),
                        required=("vendor", "date", "total"))
    assert not r.needs_review
    r = process_receipt(TEXT, StubLLM({"vendor": "KEDAI ABC", "date": "25/12/2018", "subtotal": "10.00", "tax": "0.60", "total": "11.60"}))
    assert "total" in r.low_confidence and "total_mismatch" in r.issues and r.needs_review
    r = process_receipt(TEXT, StubLLM({"vendor": "KEDAI ABC", "date": None, "total": "10.60"}), required=("vendor", "date", "total"))
    assert "missing:date" in r.issues
    r = process_receipt(TEXT, Broken())
    assert r.record is None and r.needs_review and r.issues == ["extraction_failed"]


def test_grounded():
    assert grounded("10.60", TEXT) and grounded("KEDAI ABC", TEXT) and grounded(None, TEXT)
    assert not grounded("99.99", TEXT) and not grounded("Starbucks", TEXT)


def test_rules_provider_on_text():
    rec = RulesProvider().extract("receipt", TEXT, ReceiptExtraction)
    assert rec["total"] == "10.60" and rec["subtotal"] == "10.00" and norm_date(rec["date"]) == "2018-12-25"
    ar = "كارفور\nالتاريخ 17/09/2022\nالإجمالي 357.05\nالباقي 2.95"
    rec = RulesProvider().extract("receipt", ar, ReceiptExtraction)
    assert rec["total"] == "357.05" and rec["vendor"] == "كارفور"


# ------------------------------------------------------------- metrics
def test_field_scores_with_alt_and_printed_exact():
    fs = field_scores({"vendor": "كارفور", "date": "17/09/2022", "total": "357.05"},
                      {"vendor": "Carrefour", "date": "2022-09-17", "total": "357.05"}, {"vendor": "كارفور"}, "decimal",
                      {"date": "17/09/2022"})
    assert all(v["norm"] for v in fs.values()) and fs["date"]["exact"] and not fs["vendor"]["exact"]
    fs = field_scores(None, {"total": "1"}, {}, "decimal")
    assert fs == {"total": {"exact": False, "norm": False}}


def test_bootstrap_and_pr():
    est, lo, hi = bootstrap_ci([1, 1, 0, 1] * 10, [1] * 40)
    assert est == 0.75 and lo <= est <= hi
    d, lo, hi = paired_diff_ci([1] * 20, [0] * 20, [1] * 20)
    assert d == 1 and lo == hi == 1
    pr = precision_recall([True, True, False, False], [True, False, True, False])
    assert pr["precision"] == 0.5 and pr["recall"] == 0.5
