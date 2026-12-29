"""Measured spin-adduct couplings from the spin-trap database in the EPR folder (gauss there, mT here)."""
from __future__ import annotations
import csv, os, re
from pathlib import Path

FILE = Path(os.environ.get("SPINTRAP_CSV") or Path(__file__).resolve().parent.parent / "data" / "stdb_main.csv")
SOLVENT = {"AQ": "water", "BZ": "benzene", "TO": "toluene", "MC": "dichloromethane", "ME": "methanol", "CT": "CCl4", "CF": "chloroform", "AN": "acetonitrile"}


def load() -> list[dict]:
    if not FILE.exists(): return []
    num = lambda v: float(v) if v not in ("", None) else None
    out = []
    with open(FILE, encoding="latin1", newline="") as f:
        for r in csv.DictReader(f):
            try: an, ah = num(r["AN"]), num(r["AH"])
            except (ValueError, TypeError): continue
            if not an: continue
            s = (r["SOLVENT"] or "").strip(); p = re.search(r"\baP\s*=\s*(\d+(?:\.\d+)?)", r["STDB_COMMENT"] or "")
            out.append(dict(id=r["STDB_ID"], radical=(r["RADICAL"] or "").strip().lstrip("."), trap=(r["SPINTRAP"] or "").strip(),
                            solvent=SOLVENT.get(s[:2], s), aN=round(an / 10, 3), aH=round(ah / 10, 3) if ah else None, aP=round(float(p[1]) / 10, 3) if p else None,
                            comment=(r["STDB_COMMENT"] or "").strip()))
    return out
