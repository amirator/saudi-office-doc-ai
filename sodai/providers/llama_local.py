"""Local LLM backend: Qwen2.5-1.5B-Instruct (GGUF, Q4_K_M) through llama-cpp-python on CPU.
No API key, no network, no cost. Output is constrained to the receipt JSON schema."""
from __future__ import annotations
import json, os
from pathlib import Path

DEFAULT_MODEL = Path(os.getenv("SODAI_GGUF", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))

# Frozen after tuning on dev data only (see eval/TUNING_LOG.md).
PROMPT_VERSION = "v2"
RECEIPT_SYSTEM = (
    "You extract fields from the OCR text of ONE shop receipt (English, Indonesian, Malay or Arabic). "
    "Return JSON with exactly these keys: vendor, date, subtotal, tax, service_charge, discount, total.\n"
    "- vendor: the shop or company name, usually in the first lines. Never a product name.\n"
    "- date: the transaction date only (e.g. 25/12/2018, 2022-09-15, 12 Aug 2022), copied as printed, no time. "
    "A date contains '/', '-', '.' or a month name. Never put a money amount here.\n"
    "- subtotal: the amount printed next to SUBTOTAL / Sub Total / المجموع, if any.\n"
    "- tax: the amount next to TAX / VAT / GST / PPN / PB1 / Pajak / ضريبة, if any.\n"
    "- service_charge: the amount next to Service / خدمة, if any.\n"
    "- discount: the amount next to Discount / Disc / خصم, if any.\n"
    "- total: the final amount to pay, next to TOTAL / Grand Total / Rounded Total / الإجمالي / الصافي. "
    "The total is never the cash given (CASH / Tunai / Bayar / Paid) or the change (CHANGE / Kembali / الباقي), "
    "which usually come after it and are larger or smaller round numbers.\n"
    "Copy each value exactly as it appears, keeping '.' and ','. Do not calculate or translate. "
    "Use null when a field is not printed; most receipts have no service charge or discount."
)
EXAMPLE_IN = "TOKO MAJU JAYA\nJl. Merdeka 10\n12/03/2019 14:02\n2 Kopi Susu 30.000\nSUBTOTAL 30.000\nPB1 3.000\nTOTAL 33.000\nCASH 50.000\nCHANGE 17.000"
EXAMPLE_OUT = '{"vendor": "TOKO MAJU JAYA", "date": "12/03/2019", "subtotal": "30.000", "tax": "3.000", "service_charge": null, "discount": null, "total": "33.000"}'
MAX_CHARS = 6000


class LlamaProvider:
    def __init__(self, model_path: str | Path | None = None, n_threads: int | None = None, seed: int = 7):
        from llama_cpp import Llama
        p = Path(model_path or DEFAULT_MODEL)
        if not p.exists():
            raise RuntimeError(f"GGUF model not found at {p}; run `make model`")
        self.llm = Llama(model_path=str(p), n_ctx=4096, n_threads=n_threads or os.cpu_count(), seed=seed, verbose=False)
        self.name = f"llama-{p.stem}"
        self.seed = seed

    def extract(self, doc_type: str, text: str, schema) -> dict:
        js = schema.model_json_schema()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": RECEIPT_SYSTEM},
                      {"role": "user", "content": "Receipt OCR text:\n<receipt>\n" + EXAMPLE_IN + "\n</receipt>"},
                      {"role": "assistant", "content": EXAMPLE_OUT},
                      {"role": "user", "content": "Receipt OCR text:\n<receipt>\n" + text[:MAX_CHARS] + "\n</receipt>"}],
            response_format={"type": "json_object", "schema": js},
            temperature=0.0, max_tokens=256, seed=self.seed)
        return json.loads(out["choices"][0]["message"]["content"])
