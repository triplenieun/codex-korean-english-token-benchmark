"""Run the four Korean/English workflows with a local Codex subscription."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random
import sys
from time import monotonic
from uuid import uuid4

from codex_stdio import CodexServer, ConnectionLost, ExperimentError, LimitReached
from evaluation import write_report


ROOT = Path(__file__).resolve().parent
SOL = "gpt-6.2-sol"
LUNA = "gpt-6-luna"
EFFORTS = {SOL: "medium", LUNA: "low"}
WORKFLOWS = {
    "A": [("answer_ko", "answer")],
    "B": [("answer_en", "answer"), ("translate_answer", "translation")],
    "C1": [("translate_question", "shared"), ("answer_en", "shared"), ("translate_answer", "shared")],
    "C2": [("translate_question", "translation"), ("answer_en", "answer"),
           ("translate_answer", "translation")],
}
TASKS = {
    "answer_ko": (SOL, "Answer the task in Korean. Use Korean for all prose except text the task requires verbatim."),
    "answer_en": (SOL, "Answer the task in English. Use English for all prose except text the task requires verbatim."),
    "translate_question": (LUNA, "Translate the source question into English. Output only the translated question. "
                           "Translate the instructions and any source prose without answering the question."),
    "translate_answer": (LUNA, "Translate the source answer into Korean. Output only the translated answer. "
                         "Leave any Korean prose as it is and preserve the original structure."),
}
TRANSLATION_RULE = (" Preserve conditions, exceptions, names, numbers, code, commands, identifiers, "
                    "and any text that must stay verbatim. Do not add, omit, or correct content.")
COMMON = "Use only the supplied text. Do not use tools or files. Return only the requested text."


def load_questions():
    return json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))


def schedule(questions):
    orders = list(permutations(WORKFLOWS))
    if len(questions) * 2 != len(orders):
        raise ValueError("The balanced schedule requires exactly 12 questions and two repeats.")
    Random(42).shuffle(orders)
    cases = [(question, repeat) for question in questions for repeat in (1, 2)]
    return [(question, repeat, order) for (question, repeat), order in zip(cases, orders)]


def prompt_for(stage, source):
    model, instruction = TASKS[stage]
    if model == LUNA:
        instruction += TRANSLATION_RULE
    return f"{instruction}\n{COMMON}\n\n<source>\n{source}\n</source>"


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_event(path, event):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def experiment_settings(questions):
    settings = {"questions": questions, "workflows": WORKFLOWS, "tasks": TASKS, "efforts": EFFORTS,
                "common": COMMON, "translation_rule": TRANSLATION_RULE, "order_seed": 42,
                "service_tier": "default", "protocol_version": 2}
    encoded = json.dumps(settings, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return sha256(encoded).hexdigest()


def run_case(server, question, repeat, workflow, log):
    trial = {"question": question["id"], "repeat": repeat, "workflow": workflow, "attempt": uuid4().hex}
    append_event(log, {"event": "trial_started", **trial})
    source = question["question"]
    sessions = {}
    stage = None
    started = monotonic()
    try:
        for stage, role in WORKFLOWS[workflow]:
            model = TASKS[stage][0]
            if role not in sessions:
                sessions[role] = server.new_session(model)
            session_id = sessions[role]
            prompt = prompt_for(stage, source)
            result = server.run_turn(session_id, model, EFFORTS[model], prompt)
            append_event(log, {"event": "turn", **trial, "stage": stage, "session_id": session_id,
                               "model": model, "effort": EFFORTS[model], "prompt": prompt, **result})
            if result["reroutes"] or result["tools"]:
                raise ExperimentError(f"Unexpected model reroute or tool usage in {stage}.")
            source = result["response"]
    except (ExperimentError, KeyboardInterrupt) as error:
        append_event(log, {"event": "trial_failed", **trial, "stage": stage,
                           "error": str(error) or type(error).__name__})
        raise
    append_event(log, {"event": "trial_completed", **trial, "seconds": monotonic() - started})
    for session_id in sessions.values():
        server.release_session(session_id)


def run_experiment(args, cases, log):
    completed = {(row["question"], row["repeat"], row["workflow"]) for row in read_jsonl(log)
                 if row["event"] == "trial_completed"}
    pending = [(question, repeat, [workflow for workflow in order
                                  if (question["id"], repeat, workflow) not in completed])
               for question, repeat, order in cases]
    total = sum(len(order) for _, _, order in pending)
    if not total:
        print("요청한 실험에 미완료 실행이 없습니다.")
        return
    # A lost connection invalidates the affected trial's in-memory session history.
    with ExitStack() as resources:
        server = None
        done = 0
        for question, repeat, order in pending:
            for position, workflow in enumerate(order):
                print(f"[{done + 1}/{total}] {question['id']} 반복 {repeat} · {workflow}", flush=True)
                for attempt in range(2):
                    try:
                        if server is None:
                            server = resources.enter_context(CodexServer(
                                args.codex, args.run_dir / "server.stderr.log", args.turn_timeout))
                            server.check_limits(refresh=True)
                        elif position == 0:
                            server.check_limits(refresh=True)
                        run_case(server, question, repeat, workflow, log)
                        break
                    except ConnectionLost as error:
                        print(f"연결 오류 ({attempt + 1}/2) · {error}", file=sys.stderr, flush=True)
                        resources.close()
                        server = None
                        if any(row["event"] == "trial_completed" and
                               (row["question"], row["repeat"], row["workflow"]) ==
                               (question["id"], repeat, workflow) for row in read_jsonl(log)):
                            break
                        if attempt == 1:
                            raise
                done += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("schedule", "pilot", "run", "report"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "standard")
    parser.add_argument("--codex", default="codex", help="Path to the Codex CLI executable")
    parser.add_argument("--turn-timeout", default=180, type=int, help="Maximum seconds per model turn")
    args = parser.parse_args()
    if args.turn_timeout <= 0:
        parser.error("--turn-timeout must be positive")
    questions = load_questions()
    cases = schedule(questions)
    if args.mode == "schedule":
        for question, repeat, order in cases:
            print(f"{question['id']} {repeat} {' → '.join(order)}")
        print("96 trials, 216 model turns. Pilot: 4 trials, 9 model turns.")
        return 0
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log = args.run_dir / "events.jsonl"
    signature = {"event": "experiment", "signature": experiment_settings(questions)}
    if log.exists():
        if read_jsonl(log)[:1] != [signature]:
            parser.error("The saved experiment used different settings. Use a new --run-dir.")
    else:
        append_event(log, signature)
    status = 0
    if args.mode != "report":
        try:
            run_experiment(args, cases[:1] if args.mode == "pilot" else cases, log)
        except (ExperimentError, OSError, KeyboardInterrupt) as error:
            category = "구독 한도" if isinstance(error, LimitReached) else "실행 중단"
            message = str(error) or type(error).__name__
            append_event(log, {"event": "run_stopped", "category": category, "error": message})
            print(f"{category} · {message}", file=sys.stderr)
            status = 1
    try:
        write_report(args.run_dir, questions, read_jsonl(log))
    except ValueError as error:
        print(f"평가 파일 오류 · {error}", file=sys.stderr)
        return 1
    print(f"보고서 · {args.run_dir / 'report.md'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
