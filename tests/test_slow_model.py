"""Slow: runs the real local model on two dev receipts. Excluded from CI (pytest -m "not slow")."""
import pytest
from sodai.providers.llama_local import DEFAULT_MODEL

pytestmark = pytest.mark.slow


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="GGUF model not downloaded (make model)")
def test_local_model_returns_schema_valid_json():
    from sodai.providers.llama_local import LlamaProvider
    from sodai.receipts import ReceiptExtraction, process_receipt
    from sodai.receipt_eval import load_set
    p = LlamaProvider()
    for d, text in load_set("cord_dev")[:2]:
        r = process_receipt(text, p, d.id, "idr")
        assert r.record is not None and set(r.record) == set(ReceiptExtraction.model_fields)
