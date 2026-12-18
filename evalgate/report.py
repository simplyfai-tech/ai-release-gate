"""Markdown report for a comparison: what a reviewer sees in the PR comment.

Run files can come from an untrusted pull request, so every name that comes from them (runner, suite, metric,
slice and case ids) is escaped before it reaches the comment: no links, HTML, @mentions or table breaks.
"""
from __future__ import annotations

import re

_MAX = 120
_MENTION = re.compile(r"(?<![\w])@")


def _esc(x: object) -> str:
    """Plain text safe to drop into Markdown: one line, capped, no HTML tags, link syntax, table breaks or
    @mentions. Ordinary text like `hit@5` or `1.000 -> 0.500` is left as is."""
    s = " ".join(str(x).split())
    if len(s) > _MAX:
        s = s[:_MAX] + "..."
    s = s.replace("<", "&lt;").replace("`", "'")
    s = s.replace("[", "\\[").replace("]", "\\]").replace("|", "\\|")
    return _MENTION.sub("@\u2060", s)


def _code(x: object) -> str:
    """Inline code span for an identifier; backticks and pipes in the value cannot break out."""
    s = " ".join(str(x).split())[:_MAX].replace("`", "'").replace("|", "\\|")
    return f"`{s}`"


def _fmt(x: float) -> str:
    return f"{x:+.3f}" if isinstance(x, float) else str(x)


def markdown(r: dict) -> str:
    ok = r["verdict"] == "PASS"
    lines = [f"## {'✅' if ok else '❌'} EvalGate: {r['verdict']}", "",
             f"**{_esc(r['candidate'])}** vs baseline **{_esc(r['baseline'])}** on golden set {_code(r['suite'])} "
             f"(v{_code(r['suite_hash'])}, {int(r['cases'])} cases)", ""]
    if r["violations"]:
        lines += ["**Blocking:**", *[f"- {_esc(v)}" for v in r["violations"]], ""]
    lines += ["| Metric | Baseline | Candidate | Δ | 95% CI of Δ | New failures | New passes | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
    for m, x in r["metrics"].items():
        nf = x.get("new_failures")
        lines.append(f"| {_code(m)} | {x['baseline']:.3f} | {x['candidate']:.3f} | {_fmt(x['delta'])} | "
                     f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] | {len(nf) if nf is not None else '-'} | "
                     f"{len(x['new_passes']) if nf is not None else '-'} | {x.get('mcnemar_p', '-')} |")
    metrics = list(r["metrics"])
    if r["slices"] and metrics:
        lines += ["", "<details><summary>Per slice</summary>", "",
                  "| Slice | n | " + " | ".join(f"{_code(m)} base → cand" for m in metrics) + " |",
                  "|---|---|" + "---|" * len(metrics)]
        for s, ms in r["slices"].items():
            n = next(iter(ms.values()))["n"] if ms else 0
            cells = [f"{ms[m]['baseline']:.2f} → {ms[m]['candidate']:.2f}{' ⚠️' if ms[m].get('regressed') else ''}" for m in metrics if m in ms]
            lines.append(f"| {_esc(s)} | {int(n)} | " + " | ".join(cells) + " |")
        lines += ["", "</details>"]
    flips = [(m, x) for m, x in r["metrics"].items() if x.get("new_failures") or x.get("new_passes")]
    if flips:
        lines += ["", "**Cases that flipped**", ""]
        for m, x in flips:
            if x["new_failures"]:
                lines.append(f"- {_code(m)} now failing: {', '.join(_esc(c) for c in x['new_failures'])}")
            if x["new_passes"]:
                lines.append(f"- {_code(m)} now passing: {', '.join(_esc(c) for c in x['new_passes'])}")
    return "\n".join(lines) + "\n"
