"""Build the review sheets and paired experiment report from the run log."""

from collections import Counter, defaultdict
from decimal import Decimal
import json
import re
from statistics import median


WORKFLOWS = ("A", "B", "C1", "C2")
RATES = {  # Standard Codex credits per million uncached input, cached input, and output tokens.
    "gpt-6.2-sol": (Decimal("50"), Decimal("2.5"), Decimal("250")),
    "gpt-6-luna": (Decimal("2.5"), Decimal("0.25"), Decimal("12.5")),
}
ENGLISH_LABELS = ("english", "mixed", "korean", "undetermined")
LOSS_STAGES = ("translate_question", "answer_en", "translate_answer", "undetermined")
CODE_BLOCK = re.compile(r"(?ms)^\s{0,3}(?:```|~~~)[^\n]*\n.*?(?:^\s{0,3}(?:```|~~~)[^\n]*$|\Z)")
INLINE = re.compile(r"`+[^`\n]*`+|https?://\S+|\b[a-zA-Z]+_[a-zA-Z0-9_]+\b|\b[A-Z\d-]+\b")
HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]+")
WORDS = re.compile(r"\b[a-zA-Z]{2,}(?:['’][a-zA-Z]+)?\b")
SENTENCE_WORDS = frozenset("a an and are as at be because by can for from had has have if in is it "
                           "must no not of on or should that the their then there this to was were when "
                           "which will with would your".split())


def language(text, literals):
    prose = INLINE.sub(" ", CODE_BLOCK.sub(" ", text))
    for literal in literals:
        prose = prose.replace(literal, " ")
    if not HANGUL.search(prose):
        return "english" if WORDS.search(prose) else "undetermined"
    for segment in HANGUL.split(prose):
        words = [word.lower() for word in WORDS.findall(segment)]
        if len(words) >= 2 and SENTENCE_WORDS.intersection(words):
            return "mixed"
    return "korean"


def credits(turn, ignore_cache=False):
    usage = turn["usage"]
    uncached_rate, cached_rate, output_rate = RATES[turn["model"]]
    cached = 0 if ignore_cache else usage["cachedInputTokens"]
    return ((usage["inputTokens"] - cached) * uncached_rate + cached * cached_rate
            + usage["outputTokens"] * output_rate) / 1_000_000


def completed_trials(events):
    turns = defaultdict(list)
    completed = {}
    for event in events:
        if event["event"] == "turn":
            turns[event["attempt"]].append(event)
        elif event["event"] == "trial_completed":
            stages = turns[event["attempt"]]
            key = (event["question"], event["repeat"], event["workflow"])
            completed[key] = {**event, "turns": stages, "credits": sum(map(credits, stages)),
                              "no_cache": sum(credits(turn, ignore_cache=True) for turn in stages),
                              "tokens": sum(turn["usage"]["inputTokens"] + turn["usage"]["outputTokens"]
                                            for turn in stages),
                              "reasoning": sum(turn["usage"]["reasoningOutputTokens"] for turn in stages)}
    return completed


def read_reviews(path):
    if not path.exists():
        return {}
    return {row["review_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))}


def write_json(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_reviews(directory, questions, trials):
    quality_path = directory / "quality-review.json"
    language_path = directory / "language-review.json"
    loss_path = directory / "condition-audit.json"
    previous_quality = read_reviews(quality_path)
    previous_language = read_reviews(language_path)
    previous_loss = read_reviews(loss_path)
    quality_rows, language_rows, losses = [], [], []
    for row in sorted(trials.values(), key=lambda item: item["attempt"]):
        question = questions[row["question"]]
        review_id = row["attempt"]
        final = row["turns"][-1]["response"]
        saved = previous_quality.get(review_id, {})
        checks = [{"criterion": criterion, "met": None} for criterion in question["checks"]]
        if "checks" in saved:
            checks = saved["checks"]
        if [check["criterion"] for check in checks] != question["checks"]:
            raise ValueError(f"{review_id}: the quality checklist was changed")
        korean = saved.get("natural_korean")
        critical = saved.get("critical_error")
        grades = [check["met"] for check in checks] + [korean, critical]
        if any(value is not None and type(value) is not bool for value in grades):
            raise ValueError(f"{review_id}: review grades must be true, false, or null")
        row["reviewed"] = all(value is not None for value in grades)
        row["passed"] = row["reviewed"] and all(check["met"] for check in checks) and korean and not critical
        row["critical"] = critical
        row["missed"] = sum(check["met"] is False for check in checks)
        row["check_count"] = len(checks)
        quality_rows.append({"review_id": review_id, "question": question["question"],
                             "answer": final, "checks": checks, "natural_korean": korean,
                             "critical_error": critical, "note": saved.get("note", "")})

        english_turn = next((turn for turn in row["turns"] if turn["stage"] == "answer_en"), None)
        if english_turn:
            raw_answer = english_turn["response"]
            suggested = language(raw_answer, question["literal_exclusions"])
            override = previous_language.get(review_id, {}).get("label")
            if override is not None and override not in ENGLISH_LABELS:
                raise ValueError(f"{review_id}: invalid language label {override!r}")
            row["language"] = override or suggested
            row["language_confirmed"] = override is not None
            language_rows.append({"review_id": review_id, "answer": raw_answer,
                                  "ignore_verbatim": question["literal_exclusions"],
                                  "automatic_label": suggested, "label": override})

        if row["workflow"] in {"C1", "C2"}:
            loss_marks = previous_loss.get(review_id, {}).get("misses", [])
            saved_stages = {mark["criterion"]: mark.get("first_stage") for mark in loss_marks}
            misses = [{"criterion": check["criterion"], "first_stage": saved_stages.get(check["criterion"])}
                      for check in checks if check["met"] is False]
            if any(mark["first_stage"] is not None and mark["first_stage"] not in LOSS_STAGES for mark in misses):
                raise ValueError(f"{review_id}: invalid first stage for a lost condition")
            if misses:
                losses.append({"review_id": review_id, "question": question["question"],
                               "stages": {turn["stage"]: turn["response"] for turn in row["turns"]},
                               "misses": misses})
            row["loss_stages"] = Counter(mark["first_stage"] for mark in misses)

    write_json(quality_path, quality_rows)
    write_json(language_path, language_rows)
    write_json(loss_path, losses)


def paired(trials, left, right):
    return [(row, trials[(question, repeat, right)])
            for (question, repeat, method), row in trials.items()
            if method == left and (question, repeat, right) in trials]


def savings(pairs, metric):
    baseline = sum(left[metric] for left, _ in pairs)
    candidate = sum(right[metric] for _, right in pairs)
    return (baseline - candidate) / baseline if baseline else None


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def recommendation(trials):
    candidates = []
    for method in WORKFLOWS[1:]:
        pairs = paired(trials, "A", method)
        if len(pairs) != 24 or any(not left["reviewed"] or not right["reviewed"] for left, right in pairs):
            return "전체 질문·반복의 품질 평가를 마치면 채택 기준을 판정합니다."
        if (savings(pairs, "credits") >= Decimal("0.10")
                and sum(right["passed"] for _, right in pairs) >= sum(left["passed"] for left, _ in pairs)
                and sum(right["critical"] for _, right in pairs) <= sum(left["critical"] for left, _ in pairs)):
            candidates.append((sum(right["credits"] for _, right in pairs),
                               median(right["seconds"] for _, right in pairs), method))
    if candidates:
        return f"채택 기준을 충족한 방식 중 예상 크레딧이 가장 낮은 방식은 **{min(candidates)[2]}**입니다."
    return "예상 크레딧 10% 절감과 품질 유지 기준을 모두 충족한 방식이 없습니다."


def write_report(directory, questions, events):
    trials = completed_trials(events)
    make_reviews(directory, {question["id"]: question for question in questions}, trials)
    turns = [event for event in events if event["event"] == "turn"]
    failures = [event for event in events if event["event"] == "trial_failed"]
    stops = [event for event in events if event["event"] == "run_stopped"]
    lines = ["# 한국어·영어 토큰 효율 비교", "",
             f"완료 {len(trials)}/96회 · 사용량이 기록된 턴 {len(turns)}/216개 · 실패 시도 {len(failures)}회.",
             "예상 크레딧은 공개 Standard 단가 기준이며, 아래 비교는 완료된 실행의 사용량을 집계합니다."]
    if stops and events[-1]["event"] == "run_stopped":
        lines.append(f"최근 중단 기록 · {stops[-1]['category']} · {stops[-1]['error']}")
    lines += ["", "| 방식 | 완료 | 총 토큰 | 추론 토큰 | 예상 크레딧 | 캐시 할인 없이 | 응답 중앙값 | 품질 통과 / 검토 | 중대 오류 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in WORKFLOWS:
        rows = [row for row in trials.values() if row["workflow"] == method]
        if not rows:
            lines.append(f"| {method} | 0 | — | — | — | — | — | — | — |")
            continue
        reviewed = [row for row in rows if row["reviewed"]]
        lines.append(f"| {method} | {len(rows)} | {sum(row['tokens'] for row in rows):,} | "
                     f"{sum(row['reasoning'] for row in rows):,} | {sum(row['credits'] for row in rows):.5f} | "
                     f"{sum(row['no_cache'] for row in rows):.5f} | {median(row['seconds'] for row in rows):.2f}초 | "
                     f"{sum(row['passed'] for row in reviewed)}/{len(reviewed)} | "
                     f"{sum(row['critical'] for row in reviewed) if reviewed else '—'} |")

    lines += ["", "## 메인 모델 토큰", "", "| 방식 | 메인 호출 | 입력 | 캐시된 입력 | 전체 출력 | 추론 |",
              "|---|---:|---:|---:|---:|---:|"]
    token_fields = ("inputTokens", "cachedInputTokens", "outputTokens", "reasoningOutputTokens")
    for method in WORKFLOWS:
        main_turns = [turn for row in trials.values() if row["workflow"] == method
                      for turn in row["turns"] if turn["stage"] in {"answer_ko", "answer_en"}]
        cells = [f"{sum(turn['usage'][field] for turn in main_turns):,}" for field in token_fields]
        lines.append(f"| {method} | {len(main_turns)} | {' | '.join(cells)} |")

    lines += ["", "## 짝지은 비교", "", "양수는 오른쪽 방식의 절감을, 응답 시간 차이 양수는 지연 증가를 뜻합니다.",
              "", "| 비교 | 짝 | 토큰 절감 | 크레딧 절감 | 캐시 할인 없이 | 응답 시간 차이 중앙값 |",
              "|---|---:|---:|---:|---:|---:|"]
    for left, right in (("A", "B"), ("A", "C1"), ("A", "C2"), ("B", "C2"), ("C1", "C2")):
        pairs = paired(trials, left, right)
        latency = f"{median(b['seconds'] - a['seconds'] for a, b in pairs):+.2f}초" if pairs else "—"
        lines.append(f"| {left} → {right} | {len(pairs)} | {percent(savings(pairs, 'tokens'))} | "
                     f"{percent(savings(pairs, 'credits'))} | {percent(savings(pairs, 'no_cache'))} | {latency} |")

    lines += ["", "## 영어 답변 준수 및 조건 누락", "",
              "영어 준수율의 분모는 영어·혼합·한국어로 판정된 응답이며, 수동 판정 전에는 자동 분류를 사용합니다.",
              "", "| 방식 | 영어 / 혼합 / 한국어 / 판정 불가 | 수동 확인 | 영어 준수율 | 누락된 항목 / 검토한 항목 |",
              "|---|---:|---:|---:|---:|"]
    for method in WORKFLOWS[1:]:
        rows = [row for row in trials.values() if row["workflow"] == method]
        labels = Counter(row["language"] for row in rows)
        judged = len(rows) - labels["undetermined"]
        graded = [row for row in rows if row["reviewed"]]
        missed = sum(row["missed"] for row in graded)
        checked = sum(row["check_count"] for row in graded)
        loss_rate = f"{missed}/{checked} ({missed / checked:.1%})" if checked else "—"
        lines.append(f"| {method} | {' / '.join(str(labels[label]) for label in ENGLISH_LABELS)} | "
                     f"{sum(row['language_confirmed'] for row in rows)} | "
                     f"{percent(labels['english'] / judged if judged else None)} | {loss_rate} |")

    for method in ("C1", "C2"):
        stages = Counter()
        for row in trials.values():
            if row["workflow"] == method:
                stages.update(row["loss_stages"])
        if stages:
            lines.append(f"\n{method} 첫 누락 단계 · 질문 번역 {stages['translate_question']} · 답변 생성 "
                         f"{stages['answer_en']} · 최종 번역 {stages['translate_answer']} · "
                         f"판정 불가 {stages['undetermined']} · 미검토 {stages[None]}.")
    lines += ["", "## 채택 판정", "", recommendation(trials), ""]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
