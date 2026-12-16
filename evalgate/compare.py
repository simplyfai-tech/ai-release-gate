"""Compare a candidate run with the baseline and apply the gate policy.

Policy (TOML):

  [gate]
  require_same_suite = true          # refuse runs made on different golden-set versions

  [metrics."hit@5"]
  min = 0.80                         # absolute floor for the candidate
  max_drop = 0.0                     # largest allowed drop vs baseline
  max_new_failures = 0               # pass/fail metrics: cases that passed in baseline and fail now

  [slices]
  no_regression = ["hit@5"]          # no slice may drop on these metrics...
  tolerance = 0.0                    # ...by more than this

A golden case that used to pass and now fails is a regression even when the aggregate improves, which is exactly the
case a mean hides. That is why new failures and per-slice drops are first-class rules.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from evalgate.stats import is_binary, mcnemar_exact, paired_bootstrap_ci
from evalgate.suite import Run


def load_policy(path: str | Path | None) -> dict:
    if not path:
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def compare(base: Run, cand: Run, policy: dict | None = None) -> dict:
    policy = policy or {}
    gate = policy.get("gate", {})
    rules = policy.get("metrics", {})
    violations: list[str] = []

    if gate.get("require_same_suite", True) and base.suite_hash != cand.suite_hash:
        violations.append(f"golden set changed: baseline {base.suite_hash} vs candidate {cand.suite_hash}; "
                          "re-run the baseline on the current set")
    b_ids, c_ids = set(base.by_id), set(cand.by_id)
    if b_ids != c_ids:
        violations.append(f"case mismatch: {len(b_ids - c_ids)} missing from candidate, {len(c_ids - b_ids)} extra")
    ids = sorted(b_ids & c_ids)
    bmap, cmap = base.by_id, cand.by_id

    metrics = list(rules) or [m for m in base.metric_names() if m in cand.metric_names()]
    out_metrics = {}
    for m in metrics:
        pairs = [(bmap[i].metrics[m], cmap[i].metrics[m]) for i in ids if m in bmap[i].metrics and m in cmap[i].metrics]
        if not pairs:
            violations.append(f"{m}: not reported by both runs")
            continue
        bvals, cvals = [p[0] for p in pairs], [p[1] for p in pairs]
        deltas = [c - b for b, c in pairs]
        row = {"baseline": round(sum(bvals) / len(bvals), 4), "candidate": round(sum(cvals) / len(cvals), 4),
               "delta": round(sum(deltas) / len(deltas), 4), "ci95": paired_bootstrap_ci(deltas), "n": len(pairs)}
        if is_binary(bvals + cvals):
            mids = [i for i in ids if m in bmap[i].metrics and m in cmap[i].metrics]
            row["new_failures"] = [i for i in mids if bmap[i].metrics[m] == 1 and cmap[i].metrics[m] == 0]
            row["new_passes"] = [i for i in mids if bmap[i].metrics[m] == 0 and cmap[i].metrics[m] == 1]
            row["mcnemar_p"] = mcnemar_exact(len(row["new_failures"]), len(row["new_passes"]))
        r = rules.get(m, {})
        status = []
        if "min" in r and row["candidate"] < r["min"]:
            status.append(f"below floor {r['min']}")
        if "max_drop" in r and row["delta"] < -r["max_drop"]:
            status.append(f"dropped {-row['delta']:.3f} > allowed {r['max_drop']}")
        if "max_new_failures" in r and len(row.get("new_failures", [])) > r["max_new_failures"]:
            status.append(f"{len(row['new_failures'])} golden cases now fail ({', '.join(row['new_failures'])})")
        row["violations"] = status
        violations += [f"{m}: {s}" for s in status]
        out_metrics[m] = row

    slices_cfg = policy.get("slices", {})
    tol = slices_cfg.get("tolerance", 0.0)
    out_slices = {}
    for s in sorted({c.slice for c in base.cases}):
        out_slices[s] = {}
        for m in metrics:
            b, c = base.mean(m, s), cand.mean(m, s)
            entry = {"baseline": round(b, 4), "candidate": round(c, 4), "delta": round(c - b, 4),
                     "n": sum(1 for x in base.cases if x.slice == s)}
            if m in slices_cfg.get("no_regression", []) and c - b < -tol:
                violations.append(f"{m}: slice '{s}' regressed {b:.3f} -> {c:.3f}")
                entry["regressed"] = True
            out_slices[s][m] = entry

    return {"verdict": "FAIL" if violations else "PASS", "baseline": base.runner, "candidate": cand.runner,
            "suite": base.suite, "suite_hash": base.suite_hash, "cases": len(ids),
            "metrics": out_metrics, "slices": out_slices, "violations": violations}
