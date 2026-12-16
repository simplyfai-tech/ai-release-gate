"""Golden-set hygiene: problems that make a golden set lie.

- duplicate ids, or duplicate / near-duplicate cases (inflate a slice, double-count one failure)
- held-out leakage: a held-out case that nearly repeats a dev case is no longer held out
- tiny slices: a slice with fewer than `min_slice` cases cannot support a per-slice gate
"""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations


def _tokens(case: dict, text_fields: list[str]) -> set[str]:
    text = " ".join(str(case.get(f, "")) for f in text_fields)
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def check(cases: list[dict], text_fields: list[str], near_dup: float = 0.8, min_slice: int = 3,
          slice_field: str = "slice") -> dict:
    ids = Counter(str(c["id"]) for c in cases)
    toks = {str(c["id"]): _tokens(c, text_fields) for c in cases}
    near = [(a, b, round(jaccard(toks[a], toks[b]), 2)) for a, b in combinations(toks, 2)
            if jaccard(toks[a], toks[b]) >= near_dup]
    split = {str(c["id"]): c.get("split", "dev") for c in cases}
    leaks = [(a, b, s) for a, b, s in near if {split[a], split[b]} == {"dev", "heldout"}]
    slices = Counter(c.get(slice_field, "all") for c in cases)
    problems = (["duplicate id " + i for i, n in ids.items() if n > 1]
                + [f"near-duplicate {a} ~ {b} (jaccard {s})" for a, b, s in near if (a, b, s) not in leaks]
                + [f"held-out leak {a} ~ {b} (jaccard {s})" for a, b, s in leaks]
                + [f"slice '{s}' has only {n} case(s)" for s, n in slices.items() if n < min_slice])
    return {"cases": len(cases), "slices": dict(slices), "splits": dict(Counter(split.values())),
            "problems": problems, "ok": not problems}
