from __future__ import annotations
import os
from typing import Protocol
from pydantic import BaseModel


class Provider(Protocol):
    name: str

    def extract(self, doc_type: str, text: str, schema: type[BaseModel]) -> dict: ...


def get_provider(name: str | None = None) -> Provider:
    """'mock' (default when no key), 'openai' (GPT-4o), or 'auto'."""
    name = (name or os.getenv("SODAI_PROVIDER") or "auto").lower()
    if name == "auto":
        name = "openai" if os.getenv("OPENAI_API_KEY") else "mock"
    if name == "mock":
        from .mock import MockProvider
        return MockProvider()
    if name == "openai":
        from .openai_gpt4o import OpenAIProvider
        return OpenAIProvider()
    raise ValueError(f"unknown provider {name!r}")
