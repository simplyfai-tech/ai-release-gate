# AI Release Gate

CLI and GitHub Action: `evalgate`.

**A checkpoint that decides whether a change to an AI system is safe to ship.**

Python (stdlib only) · GitHub Action · TOML policies · paired bootstrap · McNemar's exact test · Cohen's kappa

![ci](https://github.com/simplyfai-tech/ai-release-gate/actions/workflows/ci.yml/badge.svg)

---

## In plain English

AI apps change all the time: a new prompt, a new model, new search settings. A change can raise the average score and still break things that used to work. This tool is the checkpoint that answers one question: *is this change safe to ship?*

**Think of it like** a driving test on a fixed route. A good average does not get you a licence if you ran a red light on the way.

**What happens when you run it**
1. You run the old and the new version of your AI on the same fixed list of test questions with known answers.
2. The tool compares them question by question, not just on the average.
3. It blocks the change if any question that used to pass now fails, or any group of questions got worse. The report also says how sure you can be that a gain is real.

**Try it** with real results from one of my other projects (needs Python 3.11+):

```bash
git clone https://github.com/simplyfai-tech/ai-release-gate && cd ai-release-gate
pip install .
evalgate compare examples/recall-radar/runs/bm25.json examples/recall-radar/runs/dense.json \
  --policy examples/recall-radar/gate.toml
```

**What we measured:** that example is a change that raised search accuracy from 0.69 to 0.78. The gate blocks it, because 2 questions that used to work now fail.

**Words we use**
- **Golden set:** the fixed list of test questions with known right answers.
- **Slice:** a group of questions of one kind, such as "hard wording" or "exact lookups".
- **Confidence interval:** the range the true gain probably sits in. If it includes zero, the gain may be luck.

**For engineers:** A release gate for AI systems. A prompt, model or retrieval change ships only if it holds up on a version-locked golden set: no golden case that used to pass may start failing, no slice may regress, and every claimed improvement comes with a confidence interval.

## Why

Vehicle software doesn't ship because the average looks good. It ships when every test in the regression suite passes, and a test that used to pass and now fails stops the release, whatever the averages say.

AI teams mostly gate on one number: "accuracy went from 69% to 78%, ship it". EvalGate brings release-gate discipline to that decision:

- **A regression is a golden case that flipped from pass to fail**, even when the mean goes up.
- **Every slice must hold its ground.** An overall gain that sacrifices one question type is a regression for those users.
- **Small golden sets carry uncertainty.** Every delta gets a 95% confidence interval and, for pass/fail metrics, an exact significance test.
- **Results are pinned to one version of the golden set.** Edit the set and old baselines no longer compare.
- **An LLM judge has to earn its place.** Its agreement with human labels is checked before its scores can gate anything.

## The gate on real data

Scenarios 1 to 3 use real per-question results from [recall-radar](https://github.com/simplyfai-tech/recall-radar): 32 golden questions over NHTSA and FDA recalls, four retrieval configurations, one policy ([`gate.toml`](examples/recall-radar/gate.toml)). Scenario 4 gates a multi-agent design decision with real results from [bug-to-test-agents](https://github.com/simplyfai-tech/bug-to-test-agents).

### 1. Removing the reranker: blocked ❌

| Metric | Baseline (hybrid + rerank) | Candidate (hybrid) | Δ | 95% CI of Δ | New failures | McNemar p |
|---|---|---|---|---|---|---|
| hit@5 | 0.875 | 0.750 | −0.125 | [−0.250, −0.031] | 4 (H03, H06, H10, H11) | 0.125 |
| hit@1 | 0.719 | 0.531 | −0.188 | [−0.344, −0.062] | 6 | 0.031 |

The hard-paraphrase slice halves (0.67 → 0.33). The confidence interval excludes zero: the loss is real.

### 2. Accuracy goes up, and the gate still says no ❌

| Metric | Baseline (BM25) | Candidate (dense) | Δ | 95% CI of Δ | New failures | New passes | McNemar p |
|---|---|---|---|---|---|---|---|
| hit@5 | 0.688 | **0.781** | **+0.094** | [−0.062, +0.250] | **2 (Q17, Q20)** | 5 | 0.453 |

A mean-only gate ships this. EvalGate blocks it for two reasons:
- two golden questions that worked before now fail;
- the `lookup` and `paraphrase` slices regress.

The report adds a third warning on top: the "improvement" isn't significant either (the CI crosses zero, p = 0.45).

The dense retriever is better on hard paraphrases and worse on exact lookups, which is a trade-off for a human to decide, not a free win.

### 3. A real improvement: passes ✅

| Metric | Baseline (BM25) | Candidate (hybrid + rerank) | Δ | 95% CI of Δ | New failures | New passes | McNemar p |
|---|---|---|---|---|---|---|---|
| hit@5 | 0.688 | 0.875 | +0.188 | [+0.062, +0.312] | 0 | 6 | 0.031 |
| hit@1 | 0.562 | 0.719 | +0.156 | [+0.031, +0.281] | 0 | 5 | 0.063 |

No golden case lost, every slice holds, and the hit@5 gain is significant (p = 0.031).

### 4. Should the multi-agent crew replace the single agent? Passes ✅, with a caveat the gate makes visible

[bug-to-test-agents](https://github.com/simplyfai-tech/bug-to-test-agents) writes regression tests for 12 real cantools bugs; a test counts only if it fails before the fix and passes after. Baseline: one LLM call. Candidate: the LangGraph crew (triage, root cause, author, reviewer, bench feedback, up to 3 attempts). Same model, Claude Haiku 5.5. Policy: [`gate.toml`](examples/bug-to-test-agents/gate.toml).

| Metric | Single agent | Crew | Δ | 95% CI of Δ | New failures | New passes | McNemar p |
|---|---|---|---|---|---|---|---|
| fail_to_pass | 0.250 | **0.583** | **+0.333** | [+0.083, +0.583] | **0** | 4 (RG01, RG03, RG05, RG10) | 0.125 |
| first_try | 0.250 | 0.250 | 0.000 | [−0.250, +0.250] | 1 (RG06) | 1 (RG10) | 1.0 |

It passes: no bug the single agent handled is lost, and the bootstrap interval excludes zero. Two things the gate shows that a headline "3 → 7" hides:

- **The win is the retry loop, not a better first draft.** First-try quality is unchanged; it even swapped one case for another. That is the cost side of the decision: the crew spends about 4× as much to get there.
- **Twelve cases can't settle it statistically.** Four one-way flips give an exact McNemar p of 0.125, the smallest value four flips can produce; p < 0.05 needs at least six. The bootstrap says "real", the exact test says "not proven yet". The fix is a bigger golden set, not a looser threshold.

### Golden-set hygiene caught a weakness in the demo itself

`evalgate check-suite` on the same golden set reports that the `lookup` slice has 2 questions and `filtered` has 1. A slice-level rule on 1 to 2 cases is a weak signal on its own. In scenario 2, the lookup "regression" is a single question. The blocking evidence that holds up is the pair of golden questions that newly fail. That's why EvalGate treats new failures as a rule in their own right, not something derived from averages.

## How it works

```mermaid
flowchart TB
  G[("Golden set (JSONL)<br/>ids · slices · dev / held-out splits")] --> H["check-suite<br/>duplicates · held-out leaks · tiny slices"]
  G --> V["Version hash"]
  B["Baseline run<br/>per-case metrics"] --> C["compare"]
  K["Candidate run<br/>per-case metrics"] --> C
  V --> C
  P["gate.toml<br/>floors · max drop · max new failures · slice rules"] --> C
  C --> S["Per metric: Δ, paired bootstrap 95% CI,<br/>pass→fail / fail→pass flips, McNemar p"]
  C --> SL["Per slice: baseline → candidate"]
  S --> R{"Verdict"}
  SL --> R
  R -->|PASS| OK(["ship · exit 0"])
  R -->|FAIL| NO(["blocked · exit 1 · PR comment lists the flipped cases"])
  J["Judge labels vs human labels"] --> CAL["calibrate<br/>accuracy · Cohen's kappa · bias"]
  CAL -->|"kappa below threshold"| NJ(["judge not trusted to gate"])
```

**Run format:** any system can be gated. Write one JSON per run, with per-case metrics:

```json
{"suite": "my-agent", "suite_hash": "d347e38f9e3be876", "runner": "claude-sonnet-4.6 + prompt v7",
 "cases": [{"id": "Q01", "slice": "paraphrase", "metrics": {"hit@5": 1, "rr": 0.5}}]}
```

Pass/fail metrics (0/1) get flip lists and McNemar's test; continuous metrics get the bootstrap interval. `evalgate hash golden.jsonl` gives the version hash; `import-retrieval` converts rank-based retrieval results; `import-pass-fail` converts any per-case pass/fail results (`--metric fail_to_pass=valid`).

**Policy:**

```toml
[gate]
require_same_suite = true      # no comparing runs from different golden-set versions

[metrics."hit@5"]
min = 0.70                     # absolute floor
max_drop = 0.0                 # no aggregate drop
max_new_failures = 0           # no golden case may flip pass -> fail

[slices]
no_regression = ["hit@5"]
tolerance = 0.0
```

**LLM-judge calibration:** `evalgate calibrate labels.jsonl --min-kappa 0.6` takes rows of `{"id", "human", "judge"}`. A judge that always says "pass" scores 50% accuracy on a balanced set but **kappa 0**, and is rejected. EvalGate gates on agreement beyond chance, and reports the judge's bias (how much more often it passes than humans do) and the cases where it disagrees.

## Use it

**CLI:**
```bash
pip install git+https://github.com/simplyfai-tech/ai-release-gate
evalgate check-suite golden.jsonl --text-fields question --slice-field type
evalgate compare baseline.json candidate.json --policy gate.toml --md report.md   # exit 1 = blocked
evalgate calibrate judge_labels.jsonl --min-kappa 0.6
```

**GitHub Action:** gate every pull request that touches a prompt, model or retriever:
```yaml
- uses: simplyfai-tech/ai-release-gate@main
  with:
    baseline: evals/baseline.json      # committed run of what is in production
    candidate: evals/candidate.json    # produced earlier in the job by your eval script
    policy: evals/gate.toml
```
The report goes to the job summary and as a PR comment: verdict, blocking rules, metric table with confidence intervals, per-slice view, and the exact cases that flipped. This repository's CI uses the action on itself: two jobs must pass real improvements (scenarios 3 and 4) and one must block the real regression.

## Repo map

```
evalgate/suite.py      golden sets, version hash, run format
evalgate/stats.py      paired bootstrap CI, McNemar exact test, Cohen's kappa (stdlib, deterministic)
evalgate/compare.py    per-metric and per-slice comparison, TOML policy rules
evalgate/judge.py      LLM-judge calibration against human labels
evalgate/hygiene.py    duplicates, near-duplicates, held-out leakage, tiny slices
evalgate/report.py     markdown report for PR comments
evalgate/cli.py        evalgate compare | calibrate | check-suite | hash | import-retrieval | import-pass-fail
action.yml             composite GitHub Action
examples/              real runs from recall-radar and bug-to-test-agents, each with its gate.toml
tests/                 19 tests, including all four scenarios above
```

## Part of a series

EvalGate is the release gate for four agentic-AI projects, each with its own golden set:

| Project | Golden set |
|---|---|
| [gmail-mcp-least-privilege](https://github.com/simplyfai-tech/gmail-mcp-least-privilege) | 20 prompt-injection cases (14 attacks, 6 controls) |
| [recall-radar](https://github.com/simplyfai-tech/recall-radar) | 35 retrieval questions over NHTSA and FDA recalls |
| [ai-test-engineer](https://github.com/simplyfai-tech/ai-test-engineer) | 10 injected faults + 3 intended changes |
| [bug-to-test-agents](https://github.com/simplyfai-tech/bug-to-test-agents) | 12 real cantools bugs, fail-to-pass |

## Author

**Sasidhar Hari:** test and validation engineering leader moving agentic AI from proof of concept to production. I owned the release gate every vehicle software release passed at Scout Motors, and led LLM harness and golden-set evaluation for a production AI assistant at GM. [LinkedIn](https://www.linkedin.com/in/sasidharhari)

MIT licensed.

## Legal

Independent personal project. The example runs come from my own projects (recall-radar, bug-to-test-agents) and contain no third-party data beyond what those repos document.
