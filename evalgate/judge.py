"""LLM-as-judge calibration: is the judge trustworthy enough to gate on?

Input: JSONL rows {"id": ..., "human": <label>, "judge": <label>} for a labelled calibration set.
A judge whose agreement with humans is not clearly above chance must not decide releases, so the gate checks
Cohen's kappa (agreement beyond chance), not raw accuracy, and also reports the judge's bias (does it pass more
often than humans do?).
"""
from __future__ import annotations

from evalgate.stats import cohens_kappa


def calibrate(rows: list[dict], min_kappa: float = 0.6, positive: str = "pass") -> dict:
    human = [str(r["human"]) for r in rows]
    judge = [str(r["judge"]) for r in rows]
    labels = sorted(set(human) | set(judge))
    confusion = {h: {j: sum(1 for a, b in zip(human, judge) if a == h and b == j) for j in labels} for h in labels}
    kappa = cohens_kappa(human, judge)
    n = len(rows)
    out = {
        "n": n,
        "accuracy": round(sum(a == b for a, b in zip(human, judge)) / n, 4),
        "kappa": kappa,
        "min_kappa": min_kappa,
        "trusted": kappa >= min_kappa,
        "human_positive_rate": round(human.count(positive) / n, 4),
        "judge_positive_rate": round(judge.count(positive) / n, 4),
        "confusion": confusion,
        "disagreements": [r["id"] for r in rows if str(r["human"]) != str(r["judge"])],
    }
    out["bias"] = round(out["judge_positive_rate"] - out["human_positive_rate"], 4)
    return out
