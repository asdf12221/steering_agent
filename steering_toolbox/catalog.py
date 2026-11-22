"""Load the curated method catalog shipped with the package."""
from __future__ import annotations
import json
from pathlib import Path

def load_catalog() -> list[dict]:
    return json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))

def get_method(name: str) -> dict:
    normalized = name.casefold().replace("_", "-")
    for item in load_catalog():
        aliases = [item["id"], item["name"], *item.get("aliases", [])]
        if any(normalized == alias.casefold().replace("_", "-") for alias in aliases):
            return item
    raise KeyError(f"Unknown steering method: {name}")

def list_methods(*, modality: str | None = None, status: str | None = None) -> list[dict]:
    items = load_catalog()
    if modality:
        items = [item for item in items if modality.upper() in item.get("modalities", [])]
    if status:
        items = [item for item in items if item.get("implementation_status") == status]
    return items
