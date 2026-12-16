"""Golden sets and run results.

Golden set: JSONL, one case per line, each with a unique "id" and optionally a "slice" (question type, component,
attack category...) and a "split" ("dev" or "heldout").

Run results: JSON produced by any system under test, scored per case:
  {"suite": "<name>", "suite_hash": "<sha256>", "runner": "<what ran>",
   "cases": [{"id": "Q01", "slice": "paraphrase", "metrics": {"hit@5": 1, "rr": 0.5}}, ...]}

The suite hash pins results to one exact version of the golden set: if a case is added, removed or edited, the hash
changes and EvalGate refuses to compare runs made on different versions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def suite_hash(cases: list[dict]) -> str:
    canon = "\n".join(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in sorted(cases, key=lambda c: str(c["id"])))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


@dataclass
class CaseResult:
    id: str
    slice: str
    metrics: dict[str, float]


@dataclass
class Run:
    suite: str
    suite_hash: str
    runner: str
    cases: list[CaseResult] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        d = json.loads(Path(path).read_text())
        return cls(d["suite"], d["suite_hash"], d.get("runner", Path(path).stem),
                   [CaseResult(str(c["id"]), c.get("slice", "all"), {k: float(v) for k, v in c["metrics"].items()})
                    for c in d["cases"]])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"suite": self.suite, "suite_hash": self.suite_hash, "runner": self.runner,
                                          "cases": [c.__dict__ for c in self.cases]}, indent=1))

    @property
    def by_id(self) -> dict[str, CaseResult]:
        return {c.id: c for c in self.cases}

    def metric_names(self) -> list[str]:
        names: list[str] = []
        for c in self.cases:
            names += [m for m in c.metrics if m not in names]
        return names

    def mean(self, metric: str, slice_: str | None = None) -> float:
        vals = [c.metrics[metric] for c in self.cases if metric in c.metrics and (slice_ is None or c.slice == slice_)]
        return sum(vals) / len(vals) if vals else float("nan")
