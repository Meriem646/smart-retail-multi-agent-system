"""Extension point for a future product -> aisle mapping.

The CNN (5 RPC product categories) and the LSTM (134 Instacart aisles) come
from different datasets and share NO ID space, so the app does not guess a
mapping.  Aisle IDs are entered by the user.

When a validated mapping exists, drop a CSV at ``models/product_aisle_mapping.csv``
(see ``product_aisle_mapping.example.csv``) with the columns::

    class_name,aisle_id
    131_chocolate,<aisle id>

The Basket Analysis page then offers a "fill from recognised products" button.
To plug in a different source (database, API), implement ``aisle_ids_for``.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol, Sequence

from agents import InputValidationError


class ProductAisleMapper(Protocol):
    available: bool

    def aisle_ids_for(self, cnn_results: Sequence[dict]) -> list[int]: ...


class NoMapping:
    """Default: no mapping exists, so aisles must be entered manually."""
    available = False

    def aisle_ids_for(self, cnn_results: Sequence[dict]) -> list[int]:
        raise InputValidationError("No product-to-aisle mapping is configured.")


class CsvMapping:
    available = True

    def __init__(self, path: Path, valid_aisle_ids: set[int]):
        self.table: dict[str, int] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name, raw = (row.get("class_name") or "").strip(), (row.get("aisle_id") or "").strip()
                if not name or name.startswith("#"):
                    continue
                if not raw.isdigit() or int(raw) not in valid_aisle_ids:
                    raise InputValidationError(f"Mapping for '{name}' has an invalid aisle_id: {raw!r}")
                self.table[name] = int(raw)

    def aisle_ids_for(self, cnn_results: Sequence[dict]) -> list[int]:
        missing = sorted({r["predicted_class"] for r in cnn_results} - set(self.table))
        if missing:
            raise InputValidationError(f"No aisle mapping for: {', '.join(missing)}")
        return [self.table[r["predicted_class"]] for r in cnn_results]


def load_mapper(path: Path, valid_aisle_ids: set[int]) -> ProductAisleMapper:
    path = Path(path)
    return CsvMapping(path, valid_aisle_ids) if path.is_file() else NoMapping()
