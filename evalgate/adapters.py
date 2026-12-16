"""Adapters: turn another system's eval output into an EvalGate Run.

retrieval(): rank-based retrieval results, rows of {"id", "first_relevant_rank" | null}, as written by
failure-knowledge-copilot's evals/run_eval.py. Per case: hit@1, hit@5 (pass/fail) and rr (reciprocal rank, top 10).
Cases with no relevant documents (no-answer questions) are not scored on rank metrics.

pass_fail(): any per-case pass/fail results, rows of {"id", <bool fields>}, e.g. regression-crew's
evals/results/<runner>.json. Each metric is read from the first field in its fallback chain that the row has
(`first_try=first_try_valid,valid`: runners without retries pass on the first try exactly when they pass).
"""
from __future__ import annotations

import json
from pathlib import Path

from evalgate.suite import CaseResult, Run, load_jsonl, suite_hash


def retrieval(golden_path: str | Path, results_path: str | Path, runner: str, suite: str) -> Run:
    golden = load_jsonl(golden_path)
    slices = {str(g["id"]): g.get("type", g.get("slice", "all")) for g in golden if g.get("relevant_ids", [1])}
    rows = {str(r["id"]): r for r in json.loads(Path(results_path).read_text())["rows"]}
    cases = []
    for cid, sl in slices.items():
        rank = rows[cid]["first_relevant_rank"]
        cases.append(CaseResult(cid, sl, {
            "hit@1": float(rank == 1),
            "hit@5": float(rank is not None and rank <= 5),
            "rr": round(1 / rank, 4) if rank and rank <= 10 else 0.0,
        }))
    return Run(suite, suite_hash(golden), runner, cases)


def pass_fail(golden_path: str | Path, results_path: str | Path, runner: str, suite: str,
              metrics: dict[str, list[str]]) -> Run:
    golden = load_jsonl(golden_path)
    rows = {str(r["id"]): r for r in json.loads(Path(results_path).read_text())["rows"]}
    cases = []
    for g in golden:
        row = rows[str(g["id"])]
        vals = {}
        for name, chain in metrics.items():
            field = next((f for f in chain if f in row), None)
            if field is None:
                raise KeyError(f"case {g['id']}: none of {chain} in results row")
            vals[name] = float(bool(row[field]))
        cases.append(CaseResult(str(g["id"]), g.get("slice", "all"), vals))
    return Run(suite, suite_hash(golden), runner, cases)
