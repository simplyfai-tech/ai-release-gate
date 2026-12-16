"""evalgate: a release gate for AI systems, driven by golden sets.

  evalgate compare baseline.json candidate.json --policy gate.toml [--md report.md] [--json report.json]
  evalgate calibrate judge_labels.jsonl --min-kappa 0.6
  evalgate check-suite golden.jsonl --text-fields question
  evalgate hash golden.jsonl
  evalgate import-retrieval golden.jsonl results.json --runner NAME --suite NAME --out run.json
  evalgate import-pass-fail golden.jsonl results.json --metric fail_to_pass=valid --runner NAME --suite NAME --out run.json

Exit code 1 means the gate is closed: the candidate must not ship.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evalgate import adapters, hygiene, judge
from evalgate.compare import compare, load_policy
from evalgate.report import markdown
from evalgate.suite import Run, load_jsonl, suite_hash


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evalgate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="gate a candidate run against the baseline")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--policy")
    c.add_argument("--md", help="write the markdown report here")
    c.add_argument("--json", help="write the full comparison here")

    k = sub.add_parser("calibrate", help="check an LLM judge against human labels")
    k.add_argument("labels")
    k.add_argument("--min-kappa", type=float, default=0.6)
    k.add_argument("--positive", default="pass")

    h = sub.add_parser("check-suite", help="golden-set hygiene: duplicates, held-out leakage, tiny slices")
    h.add_argument("golden")
    h.add_argument("--text-fields", default="question", help="comma-separated fields compared for near-duplicates")
    h.add_argument("--near-dup", type=float, default=0.8)
    h.add_argument("--min-slice", type=int, default=3)
    h.add_argument("--slice-field", default="slice")

    s = sub.add_parser("hash", help="version hash of a golden set")
    s.add_argument("golden")

    r = sub.add_parser("import-retrieval", help="convert rank-based retrieval results into a run")
    r.add_argument("golden")
    r.add_argument("results")
    r.add_argument("--runner", required=True)
    r.add_argument("--suite", required=True)
    r.add_argument("--out", required=True)

    p = sub.add_parser("import-pass-fail", help="convert per-case pass/fail results into a run")
    p.add_argument("golden")
    p.add_argument("results")
    p.add_argument("--metric", action="append", required=True,
                   help="NAME=field[,fallback...]; repeatable, e.g. fail_to_pass=valid")
    p.add_argument("--runner", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "compare":
        res = compare(Run.load(a.baseline), Run.load(a.candidate), load_policy(a.policy))
        md = markdown(res)
        print(md)
        if a.md:
            Path(a.md).write_text(md)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "PASS" else 1
    if a.cmd == "calibrate":
        out = judge.calibrate(load_jsonl(a.labels), a.min_kappa, a.positive)
        print(json.dumps(out, indent=2))
        return 0 if out["trusted"] else 1
    if a.cmd == "check-suite":
        out = hygiene.check(load_jsonl(a.golden), a.text_fields.split(","), a.near_dup, a.min_slice, a.slice_field)
        print(json.dumps(out, indent=2))
        return 0 if out["ok"] else 1
    if a.cmd == "hash":
        print(suite_hash(load_jsonl(a.golden)))
        return 0
    if a.cmd == "import-pass-fail":
        spec = {m.split("=", 1)[0]: m.split("=", 1)[1].split(",") for m in a.metric}
        adapters.pass_fail(a.golden, a.results, a.runner, a.suite, spec).save(a.out)
        print(f"wrote {a.out}")
        return 0
    if a.cmd == "import-retrieval":
        adapters.retrieval(a.golden, a.results, a.runner, a.suite).save(a.out)
        print(f"wrote {a.out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
