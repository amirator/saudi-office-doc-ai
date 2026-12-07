"""Frozen evaluation splits and the leakage guard.

Test ids (CORD v2 test, SROIE test, CORU Arabic-40) were committed before any scoring
(see `git log eval/splits`). Tuning may only touch dev ids: CORD validation and SROIE train.
`assert_dev_only` is called by the tuning runner on every id it reads; tests check it raises on test ids.
"""
from __future__ import annotations
import hashlib, json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "eval" / "splits"
TEST_FILES = ["cord_test.json", "sroie_test.json", "coru_ar_candidates.json"]
DEV_FILES = ["dev_cord_validation.json", "dev_sroie_train.json"]


class LeakageError(RuntimeError):
    pass


def _load(name: str) -> dict:
    return json.loads((SPLITS / name).read_text(encoding="utf-8"))


def lock_ok() -> dict[str, bool]:
    lock = _load("LOCK.json")
    return {f: hashlib.sha256((SPLITS / f).read_bytes()).hexdigest() == h for f, h in lock.items()}


def _ids(doc: dict) -> list[str]:
    if "ids" in doc:
        return list(doc["ids"])
    return [f"coru-test-{Path(c['file_name']).stem}" if isinstance(c, dict) else f"coru-test-{Path(c).stem}"
            for c in doc["candidates"]]


@lru_cache(maxsize=None)
def test_ids() -> frozenset[str]:
    out: set[str] = set()
    for f in TEST_FILES:
        out |= set(_ids(_load(f)))
    return frozenset(out)


@lru_cache(maxsize=None)
def dev_ids() -> frozenset[str]:
    out: set[str] = set()
    for f in DEV_FILES:
        out |= set(_ids(_load(f)))
    return frozenset(out)


def split_ids(name: str) -> list[str]:
    return _ids(_load(name))


def assert_dev_only(ids) -> None:
    """Raise LeakageError if any id is a frozen test id or is not in the frozen dev lists."""
    ids = list(ids)
    bad = [i for i in ids if i in test_ids()]
    if bad:
        raise LeakageError(f"{len(bad)} test id(s) passed to tuning, e.g. {bad[:3]}")
    unknown = [i for i in ids if i not in dev_ids()]
    if unknown:
        raise LeakageError(f"{len(unknown)} id(s) not in the frozen dev lists, e.g. {unknown[:3]}")
