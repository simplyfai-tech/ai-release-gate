"""Run: python -m unittest discover tests -v   (stdlib only)"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evalgate import hygiene, judge
from evalgate.compare import compare, load_policy
from evalgate.report import markdown
from evalgate.stats import cohens_kappa, mcnemar_exact, paired_bootstrap_ci
from evalgate.suite import CaseResult, Run

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "recall-radar"
POLICY = load_policy(EX / "gate.toml")


def run(name: str) -> Run:
    return Run.load(EX / "runs" / f"{name}.json")


def synthetic(values: dict[str, float], slice_of=lambda i: "s", h="h1") -> Run:
    return Run("t", h, "x", [CaseResult(i, slice_of(i), {"pass": v}) for i, v in values.items()])


class StatsTests(unittest.TestCase):
    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(0, 6), 0.0312)   # 2 * 0.5**6
        self.assertEqual(mcnemar_exact(3, 3), 1.0)

    def test_bootstrap_is_deterministic_and_brackets_the_mean(self):
        d = [0, 0, 1, 1, 1, 0, 1, 0, 1, 1]
        lo, hi = paired_bootstrap_ci(d)
        self.assertEqual((lo, hi), paired_bootstrap_ci(d))
        self.assertTrue(lo <= 0.6 <= hi)

    def test_kappa(self):
        self.assertEqual(cohens_kappa(["p", "f", "p", "f"], ["p", "f", "p", "f"]), 1.0)
        self.assertEqual(cohens_kappa(["p", "p", "f", "f"], ["p", "f", "p", "f"]), 0.0)


class RealScenarioTests(unittest.TestCase):
    """The three scenarios in the README, on real recall-radar eval results."""

    def test_removing_the_reranker_is_blocked(self):
        r = compare(run("hybrid_rerank"), run("hybrid"), POLICY)
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["metrics"]["hit@5"]["new_failures"], ["H03", "H06", "H10", "H11"])
        self.assertLess(r["metrics"]["hit@5"]["ci95"][1], 0)  # the drop is real: CI excludes zero

    def test_aggregate_gain_with_new_failures_is_blocked(self):
        r = compare(run("bm25"), run("dense"), POLICY)
        self.assertGreater(r["metrics"]["hit@5"]["delta"], 0)     # the mean improved...
        self.assertEqual(r["verdict"], "FAIL")                     # ...and the gate still says no
        self.assertEqual(r["metrics"]["hit@5"]["new_failures"], ["Q17", "Q20"])
        self.assertGreater(r["metrics"]["hit@5"]["mcnemar_p"], 0.05)

    def test_significant_improvement_passes(self):
        r = compare(run("bm25"), run("hybrid_rerank"), POLICY)
        self.assertEqual((r["verdict"], r["violations"]), ("PASS", []))
        self.assertGreater(r["metrics"]["hit@5"]["ci95"][0], 0)
        self.assertLess(r["metrics"]["hit@5"]["mcnemar_p"], 0.05)

    def test_report_names_flipped_cases(self):
        md = markdown(compare(run("bm25"), run("dense"), POLICY))
        self.assertIn("EvalGate: FAIL", md)
        self.assertIn("now failing: Q17, Q20", md)


class PolicyTests(unittest.TestCase):
    def test_changed_golden_set_is_refused(self):
        r = compare(synthetic({"a": 1}), synthetic({"a": 1}, h="h2"), {})
        self.assertTrue(any("golden set changed" in v for v in r["violations"]))

    def test_missing_cases_are_refused(self):
        r = compare(synthetic({"a": 1, "b": 1}), synthetic({"a": 1}), {})
        self.assertTrue(any("case mismatch" in v for v in r["violations"]))

    def test_floor_drop_and_new_failure_rules(self):
        base = synthetic({"a": 1, "b": 1, "c": 0, "d": 1})
        cand = synthetic({"a": 1, "b": 0, "c": 1, "d": 1})
        self.assertEqual(compare(base, cand, {"metrics": {"pass": {"max_drop": 0.0}}})["verdict"], "PASS")  # mean unchanged
        r = compare(base, cand, {"metrics": {"pass": {"max_new_failures": 0}}})
        self.assertEqual((r["verdict"], r["metrics"]["pass"]["new_failures"]), ("FAIL", ["b"]))
        self.assertEqual(compare(base, cand, {"metrics": {"pass": {"min": 0.9}}})["verdict"], "FAIL")

    def test_slice_regression_rule(self):
        sl = lambda i: "x" if i in "ab" else "y"
        base = synthetic({"a": 1, "b": 1, "c": 0, "d": 0}, sl)
        cand = synthetic({"a": 1, "b": 0, "c": 1, "d": 0}, sl)
        r = compare(base, cand, {"metrics": {"pass": {}}, "slices": {"no_regression": ["pass"]}})
        self.assertIn("pass: slice 'x' regressed 1.000 -> 0.500", r["violations"])


class JudgeAndHygieneTests(unittest.TestCase):
    def test_judge_that_always_passes_is_not_trusted(self):
        rows = [{"id": i, "human": h, "judge": "pass"} for i, h in enumerate(["pass", "fail"] * 10)]
        c = judge.calibrate(rows)
        self.assertEqual((c["accuracy"], c["kappa"], c["trusted"], c["bias"]), (0.5, 0.0, False, 0.5))

    def test_good_judge_is_trusted(self):
        human = ["pass"] * 10 + ["fail"] * 10
        judged = ["pass"] * 9 + ["fail"] + ["fail"] * 9 + ["pass"]
        c = judge.calibrate([{"id": i, "human": h, "judge": j} for i, (h, j) in enumerate(zip(human, judged))])
        self.assertTrue(c["trusted"])
        self.assertEqual(c["disagreements"], [9, 19])

    def test_heldout_leak_and_tiny_slice(self):
        cases = [{"id": 1, "question": "brake fluid warning light missing", "split": "dev", "slice": "a"},
                 {"id": 2, "question": "brake fluid warning light is missing", "split": "heldout", "slice": "a"},
                 {"id": 3, "question": "ventilator stops", "slice": "b"}]
        p = hygiene.check(cases, ["question"], near_dup=0.8, min_slice=2)["problems"]
        self.assertTrue(any(x.startswith("held-out leak 1 ~ 2") for x in p))
        self.assertIn("slice 'b' has only 1 case(s)", p)

    def test_real_copilot_golden_set_flags_small_slices(self):
        from evalgate.suite import load_jsonl
        p = hygiene.check(load_jsonl(EX / "golden_set.jsonl"), ["question"], slice_field="type")["problems"]
        self.assertEqual(p, ["slice 'lookup' has only 2 case(s)", "slice 'filtered' has only 1 case(s)"])


class CrewExampleTests(unittest.TestCase):
    """Real results from bug-to-test-agents: single LLM call vs the LangGraph crew, on 12 cantools bugs."""
    EXC = ROOT / "examples" / "bug-to-test-agents"

    def test_adapter_reproduces_committed_runs_with_fallback_chain(self):
        from evalgate import adapters
        spec = {"fail_to_pass": ["valid"], "first_try": ["first_try_valid", "valid"]}
        for r in ("single", "crew"):
            got = adapters.pass_fail(self.EXC / "golden_set.jsonl", self.EXC / "raw" / f"{r}.json", "x", "bug-to-test-agents", spec)
            want = Run.load(self.EXC / "runs" / f"{r}.json")
            self.assertEqual(got.suite_hash, want.suite_hash)
            self.assertEqual({c.id: c.metrics for c in got.cases}, {c.id: c.metrics for c in want.cases})

    def test_crew_replaces_single_without_losing_a_case(self):
        pol = load_policy(self.EXC / "gate.toml")
        res = compare(Run.load(self.EXC / "runs" / "single.json"), Run.load(self.EXC / "runs" / "crew.json"), pol)
        f2p = res["metrics"]["fail_to_pass"]
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual((f2p["new_failures"], f2p["new_passes"]), ([], ["RG01", "RG03", "RG05", "RG10"]))
        self.assertEqual(f2p["mcnemar_p"], 0.125)      # 4 one-way flips: the smallest p an exact test can give
        self.assertGreater(f2p["ci95"][0], 0)          # while the bootstrap CI already excludes zero
        back = compare(Run.load(self.EXC / "runs" / "crew.json"), Run.load(self.EXC / "runs" / "single.json"), pol)
        self.assertEqual(back["verdict"], "FAIL")      # going back to the single agent loses 4 bugs


class CliTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "evalgate", *args], cwd=ROOT, capture_output=True, text=True)

    def test_exit_codes(self):
        self.assertEqual(self.cli("compare", f"{EX}/runs/bm25.json", f"{EX}/runs/hybrid_rerank.json", "--policy", f"{EX}/gate.toml").returncode, 0)
        self.assertEqual(self.cli("compare", f"{EX}/runs/hybrid_rerank.json", f"{EX}/runs/hybrid.json", "--policy", f"{EX}/gate.toml").returncode, 1)

    def test_report_files(self):
        with tempfile.TemporaryDirectory() as d:
            self.cli("compare", f"{EX}/runs/bm25.json", f"{EX}/runs/dense.json", "--policy", f"{EX}/gate.toml",
                     "--md", f"{d}/r.md", "--json", f"{d}/r.json")
            self.assertEqual(json.loads(Path(d, "r.json").read_text())["verdict"], "FAIL")
            self.assertTrue(Path(d, "r.md").read_text().startswith("## ❌ EvalGate: FAIL"))


if __name__ == "__main__":
    unittest.main()


class ReportEscaping(unittest.TestCase):
    def test_untrusted_names_cannot_inject_markdown(self):
        from evalgate.report import markdown
        evil = "x](https://evil.example) <img src=x> @octocat | `code`"
        r = {"verdict": "PASS", "candidate": evil, "baseline": "base", "suite": evil, "suite_hash": "abc",
             "cases": 1, "violations": [evil], "metrics": {}, "slices": {}}
        import re
        prose = re.sub(r"`[^`]*`", "", markdown(r))  # code spans render literally, so check the rest
        self.assertNotIn("<img", prose)
        self.assertIsNone(re.search(r"(?<!\\)\]\(https://evil", prose))  # only escaped \] may precede (
        self.assertNotIn("@octocat", prose)
        self.assertEqual(markdown(r).count("\n|---"), 1)  # pipes cannot open extra table rows
