"""Real GPT-4o backend using OpenAI Structured Outputs (strict JSON schema from Pydantic).

Reads OPENAI_API_KEY. Model defaults to gpt-4o (override with SODAI_OPENAI_MODEL).
Retries with exponential backoff + jitter on timeouts, 408, 429 and 5xx.
"""
from __future__ import annotations
import os, random, time
from pydantic import BaseModel

SYSTEM = (
    "You extract structured data from Saudi office documents written in Arabic or English. "
    "Copy identifiers (invoice numbers, VAT numbers, IBANs) exactly as printed, converting Arabic-Indic digits to ASCII. "
    "Return dates as ISO YYYY-MM-DD (convert Hijri only if a Gregorian date is not printed). Return amounts as numbers "
    "without currency symbols or thousands separators. VAT rates are fractions (15% -> 0.15). Use null for anything not "
    "present; never guess. Write summaries and action items in the document's own language. For every top-level field "
    "add an entry in 'confidences' with your confidence from 0 to 1."
)


class OpenAIProvider:
    name = "openai-gpt-4o"

    def __init__(self, model: str | None = None, max_retries: int = 5):
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set; use --provider mock")
        from openai import OpenAI
        self.client = OpenAI(api_key=key, timeout=60)
        self.model = model or os.getenv("SODAI_OPENAI_MODEL", "gpt-4o")
        self.max_retries = max_retries
        self.name = f"openai-{self.model}"

    def extract(self, doc_type: str, text: str, schema: type[BaseModel]) -> dict:
        import openai
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.parse(
                    model=self.model,
                    temperature=0,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Document type: {doc_type}\n\n<document>\n{text}\n</document>"}],
                    response_format=schema,
                )
                msg = resp.choices[0].message
                if msg.refusal:
                    raise RuntimeError(f"model refused: {msg.refusal}")
                return msg.parsed.model_dump()
            except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as e:
                err = e
            except openai.APIStatusError as e:
                if e.status_code not in (408, 429) and e.status_code < 500:
                    raise
                err = e
            if attempt == self.max_retries:
                raise err
            time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))
