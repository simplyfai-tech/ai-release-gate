"""Markdown report for a comparison: what a reviewer sees in the PR comment."""
from __future__ import annotations


def _fmt(x: float) -> str:
    return f"{x:+.3f}" if isinstance(x, float) else str(x)


def markdown(r: dict) -> str:
    ok = r["verdict"] == "PASS"
    lines = [f"## {'✅' if ok else '❌'} EvalGate: {r['verdict']}", "",
             f"**{r['candidate']}** vs baseline **{r['baseline']}** on golden set `{r['suite']}` "
             f"(v`{r['suite_hash']}`, {r['cases']} cases)", ""]
    if r["violations"]:
        lines += ["**Blocking:**", *[f"- {v}" for v in r["violations"]], ""]
    lines += ["| Metric | Baseline | Candidate | Δ | 95% CI of Δ | New failures | New passes | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
    for m, x in r["metrics"].items():
        nf = x.get("new_failures")
        lines.append(f"| `{m}` | {x['baseline']:.3f} | {x['candidate']:.3f} | {_fmt(x['delta'])} | "
                     f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] | {len(nf) if nf is not None else '-'} | "
                     f"{len(x['new_passes']) if nf is not None else '-'} | {x.get('mcnemar_p', '-')} |")
    metrics = list(r["metrics"])
    if r["slices"] and metrics:
        lines += ["", "<details><summary>Per slice</summary>", "",
                  "| Slice | n | " + " | ".join(f"`{m}` base → cand" for m in metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        for s, ms in r["slices"].items():
            n = next(iter(ms.values()))["n"] if ms else 0
            cells = [f"{ms[m]['baseline']:.2f} → {ms[m]['candidate']:.2f}{' ⚠️' if ms[m].get('regressed') else ''}" for m in metrics if m in ms]
            lines.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
        lines += ["", "</details>"]
    flips = [(m, x) for m, x in r["metrics"].items() if x.get("new_failures") or x.get("new_passes")]
    if flips:
        lines += ["", "**Cases that flipped**", ""]
        for m, x in flips:
            if x["new_failures"]:
                lines.append(f"- `{m}` now failing: {', '.join(x['new_failures'])}")
            if x["new_passes"]:
                lines.append(f"- `{m}` now passing: {', '.join(x['new_passes'])}")
    return "\n".join(lines) + "\n"
