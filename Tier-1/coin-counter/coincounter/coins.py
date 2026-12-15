"""Egyptian coin specifications.

Diameters / looks come from public numismatic catalogues (Numista, Wikipedia,
Numismatic News) - verify against your own coins with a calliper and edit the
table (or pass ``--coin-table my.json``) if yours differ. Egypt announced a new
2-pound coin and a revised 1-pound coin in April 2026: add them to a JSON table
once you know their size and colour.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

LOOKS = ("silver", "gold", "bimetal")


@dataclass(frozen=True)
class CoinType:
    name: str
    value: float          # in Egyptian pounds
    diameter_mm: float
    look: str             # silver | gold | bimetal (gold centre inside a silver ring)
    note: str = ""
    hole: bool = False    # round hole in the centre (25 piastres 1993)
    design: str = ""      # optional photo of one face, used to tell same-size, same-colour coins apart


DEFAULT_TABLE: List[CoinType] = [
    CoinType("25 piastres", 0.25, 21.0, "silver", "nickel-plated steel, 4.5 g, 2008-"),
    CoinType("50 piastres", 0.50, 23.0, "gold", "brass-plated steel, 2007-"),
    CoinType("1 pound", 1.00, 25.0, "bimetal", "brass-plated centre in nickel-plated ring, 2005-"),
    CoinType("50 piastres (2005 issue)", 0.50, 25.0, "gold", "older brass 50 PT - same size as the pound"),
]


def load_table(path: str | Path) -> List[CoinType]:
    """JSON: [{"name": "...", "value": 0.25, "diameter_mm": 21.0, "look": "silver"}, ...]

    Optional keys: ``note``, ``hole`` (true/false) and ``design`` (image path, relative to the JSON file).
    """
    path = Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    table = [CoinType(r["name"], float(r["value"]), float(r["diameter_mm"]), r.get("look", "silver"), r.get("note", ""),
                      bool(r.get("hole", False)), str(path.parent / r["design"]) if r.get("design") else "")
             for r in rows]
    for t in table:
        if t.look not in LOOKS:
            raise ValueError(f"look must be one of {LOOKS}, got {t.look!r} for {t.name}")
    return table


def diameter_range(table: Sequence[CoinType]):
    ds = [t.diameter_mm for t in table]
    return min(ds), max(ds)
