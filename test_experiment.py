import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from codex_stdio import ExperimentError, turn_usage
from evaluation import completed_trials, credits, language, write_report
from experiment import LUNA, SOL, WORKFLOWS, load_questions, read_jsonl, run_case, schedule


class FakeServer:
    def __init__(self):
        self.sessions = []
        self.released = []
        self.turns = []

    def new_session(self, model):
        self.sessions.append(model)
        return f"session-{len(self.sessions)}"

    def release_session(self, session_id):
        self.released.append(session_id)

    def run_turn(self, session_id, model, effort, prompt):
        self.turns.append((session_id, model, effort, prompt))
        return {"turn_id": f"turn-{len(self.turns)}", "response": f"response {len(self.turns)}",
                "usage": {"inputTokens": 100, "cachedInputTokens": 40, "outputTokens": 20,
                          "reasoningOutputTokens": 5}, "seconds": 0.5, "reroutes": [], "tools": []}


class ExperimentTests(unittest.TestCase):
    def test_balanced_schedule(self):
        cases = schedule(load_questions())
        self.assertEqual(len(cases), 24)
        self.assertEqual(len({order for _, _, order in cases}), 24)
        self.assertEqual(sum(len(WORKFLOWS[method]) for _, _, order in cases for method in order), 216)

    def test_c_workflows_share_prompts_but_have_different_session_histories(self):
        question = load_questions()[0]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "log.jsonl"
            one, two = FakeServer(), FakeServer()
            run_case(one, question, 1, "C1", log)
            run_case(two, question, 1, "C2", log)
            self.assertEqual([turn[0] for turn in one.turns], ["session-1"] * 3)
            self.assertEqual([turn[0] for turn in two.turns], ["session-1", "session-2", "session-1"])
            self.assertEqual([turn[1:3] for turn in one.turns], [(LUNA, "low"), (SOL, "medium"), (LUNA, "low")])
            self.assertEqual([turn[1:] for turn in one.turns], [turn[1:] for turn in two.turns])
            self.assertIn("<source>\nresponse 1\n</source>", two.turns[1][-1])
            self.assertIn("<source>\nresponse 2\n</source>", two.turns[2][-1])
            self.assertNotIn(question["question"], two.turns[1][-1])
            self.assertEqual(len(completed_trials(read_jsonl(log))), 2)

    def test_usage_counters_and_credits(self):
        before = {"inputTokens": 50, "cachedInputTokens": 25, "outputTokens": 10, "reasoningOutputTokens": 2}
        after = {"inputTokens": 150, "cachedInputTokens": 65, "outputTokens": 30, "reasoningOutputTokens": 7}
        usage = turn_usage(before, after)
        self.assertEqual(usage, {"inputTokens": 100, "cachedInputTokens": 40, "outputTokens": 20,
                                 "reasoningOutputTokens": 5})
        self.assertEqual(str(credits({"model": SOL, "usage": usage})), "0.0081")
        self.assertEqual(str(credits({"model": SOL, "usage": usage}, ignore_cache=True)), "0.01")
        with self.assertRaises(ExperimentError):
            turn_usage(after, before)
        with self.assertRaises(ExperimentError):
            turn_usage(before, None)

    def test_language_ignores_code_and_required_literals(self):
        self.assertEqual(language("Owner: 민지. Release on June 12.", ["민지"]), "english")
        self.assertEqual(language("Use `한글` as the name.\n```python\n# 코드\n```", []), "english")
        self.assertEqual(language("이 항목은 내부 검토 대상으로 보낸다. It must be reviewed.", []), "mixed")
        self.assertEqual(language("고객의 ID를 확인합니다.", []), "korean")
        self.assertEqual(language("`[[0, 1]]`", []), "undetermined")

    def test_review_is_blind_and_preserves_grading_on_refresh(self):
        questions = load_questions()
        with TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / "log.jsonl"
            run_case(FakeServer(), questions[0], 1, "C1", log)
            events = read_jsonl(log)
            write_report(path, questions, events)
            quality = path / "quality-review.json"
            rows = json.loads(quality.read_text(encoding="utf-8"))
            self.assertNotIn("workflow", rows[0])
            rows[0]["checks"][0]["met"] = False
            quality.write_text(json.dumps(rows), encoding="utf-8")
            write_report(path, questions, events)
            self.assertEqual(json.loads(quality.read_text(encoding="utf-8")), rows)
            audit = json.loads((path / "condition-audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit[0]["misses"], [{"criterion": questions[0]["checks"][0], "first_stage": None}])


if __name__ == "__main__":
    unittest.main()
