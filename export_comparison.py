"""Export the completed experiment as a standalone, offline HTML comparison."""

import argparse
from html import escape
import json
from pathlib import Path
import re

from evaluation import completed_trials
from experiment import ROOT, load_questions, read_jsonl


STRATEGIES = {
    "A": ("한국어 직접", "한국어 질문 → 한국어 답변"),
    "B": ("답변만 번역", "한국어 질문 → 영어 답변 → 한국어 번역"),
    "C1": ("한 세션에서 양방향 번역", "영어 질문·답변·한국어 번역을 같은 세션에서 진행"),
    "C2": ("두 세션에서 양방향 번역", "번역 세션과 영어 답변 세션을 분리"),
}
TOPICS = {
    "code-01": "Python 내부 리스트 참조", "code-02": "SQL 집계와 NULL",
    "code-03": "Git 스테이징과 작업 트리", "code-04": "Python 가변 기본값",
    "summary-01": "회의 메모", "summary-02": "업로드 중단 공지",
    "summary-03": "주간 전환 지표", "summary-04": "고객 지원 인수인계",
    "reason-01": "회의 가능 시간", "reason-02": "예산 내 최적 조합",
    "reason-03": "최소 종료일", "reason-04": "문의 우선순위 규칙",
}


INLINE = re.compile(r"(`+)([^`]+)\1|(\*\*)(.+?)\3")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
LIST = re.compile(r"^\s{0,3}([-*+]|\d+[.)])\s+(.+)$")


def inline(text):
    output = []
    start = 0
    for match in INLINE.finditer(text):
        output.append(escape(text[start:match.start()]))
        if match[1]:
            output.append(f"<code>{escape(match[2])}</code>")
        else:
            output.append(f"<strong>{inline(match[4])}</strong>")
        start = match.end()
    output.append(escape(text[start:]))
    return "".join(output)


def markdown(text):
    """Render the Markdown forms used in this dataset, escaping text and code."""
    def cells(line):
        return re.split(r"(?<!\\)\|", line.strip().strip("|"))

    def is_table(lines, index):
        return (index + 1 < len(lines) and lines[index].lstrip().startswith("|") and
                all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells(lines[index + 1])))

    def table_row(line, tag):
        scope = ' scope="col"' if tag == "th" else ""
        contents = [inline(cell.strip().replace(r"\|", "|")) for cell in cells(line)]
        return "<tr>" + "".join(f"<{tag}{scope}>{cell}</{tag}>" for cell in contents) + "</tr>"

    lines = text.splitlines()
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
        elif fence := FENCE.match(line):
            index += 1
            block = []
            while index < len(lines) and not re.fullmatch(
                rf"\s*{fence[1][0]}{{{len(fence[1])},}}\s*", lines[index]
            ):
                block.append(lines[index])
                index += 1
            result.append(f'<pre tabindex="0"><code>{escape(chr(10).join(block))}</code></pre>')
            index += 1
        elif is_table(lines, index):
            header = table_row(line, "th")
            index += 2
            body = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                body.append(table_row(lines[index], "td"))
                index += 1
            result.append('<div class="table-scroll" tabindex="0" role="region" aria-label="표">'
                          f'<table><thead>{header}</thead><tbody>{"".join(body)}</tbody></table></div>')
        elif heading := HEADING.match(line):
            level = min(6, 3 + len(heading[1]))
            result.append(f"<h{level}>{inline(heading[2])}</h{level}>")
            index += 1
        elif bullet := LIST.match(line):
            ordered = bullet[1][0].isdigit()
            tag = "ol" if ordered else "ul"
            start_attr = f' start="{bullet[1][:-1]}"' if ordered and bullet[1][:-1] != "1" else ""
            items = []
            while index < len(lines) and (item := LIST.match(lines[index])) and item[1][0].isdigit() == ordered:
                items.append(f"<li>{inline(item[2])}</li>")
                index += 1
            result.append(f"<{tag}{start_attr}>{''.join(items)}</{tag}>")
        else:
            paragraph = [inline(line)]
            index += 1
            while (index < len(lines) and lines[index].strip() and not FENCE.match(lines[index]) and
                   not HEADING.match(lines[index]) and not LIST.match(lines[index]) and not is_table(lines, index)):
                paragraph.append(inline(lines[index]))
                index += 1
            result.append(f"<p>{'<br>'.join(paragraph)}</p>")
    return "\n".join(result)


def review_label(review):
    grades = [item["met"] for item in review.get("checks", [])]
    natural = review.get("natural_korean")
    critical = review.get("critical_error")
    if not grades or None in [*grades, natural, critical]:
        return "pending", "품질 미검토"
    return ("pass", "품질 통과") if all(grades) and natural and not critical else ("fail", "품질 미통과")


def strategy_card(method, trial, reviews, case_id):
    name, description = STRATEGIES[method]
    title_id = f"{case_id}-{method}"
    heading = (f'<header class="card-head"><div class="card-title"><span class="strategy-code">{method}</span>'
               f'<h3 id="{title_id}">{name}</h3></div><p>{description}</p></header>')
    if trial is None:
        return (f'<article class="card" data-strategy="{method}" aria-labelledby="{title_id}">'
                f'{heading}<p class="unavailable">완료된 답변이 없습니다.</p></article>')
    review = reviews.get(trial["attempt"], {})
    label_type, label = review_label(review)
    turns = {turn["stage"]: turn["response"] for turn in trial["turns"]}
    final = trial["turns"][-1]["response"]
    usage = (f'<dl class="trial-usage" aria-label="이 실행의 사용량">'
             f'<div><dt>총 토큰</dt><dd>{trial["tokens"]:,}</dd></div>'
             f'<div><dt>예상 크레딧</dt><dd>{trial["credits"]:.5f}</dd></div></dl>')
    label_markup = f'<div class="answer-label"><span>한국어 답변</span><span class="quality {label_type}">{label}</span></div>'
    note = review.get("note")
    note_markup = f'<p class="review-note">{escape(note)}</p>' if note else ""
    intermediates = "".join(
        f'<details><summary>{stage_label}</summary><div class="prose intermediate" lang="en">'
        f'{markdown(turns[stage])}</div></details>'
        for stage, stage_label in (("translate_question", "영어 질문"), ("answer_en", "영어 답변")) if stage in turns
    )
    footer = f'<div class="intermediates">{intermediates}</div>' if intermediates else ""
    return (f'<article class="card" data-strategy="{method}" aria-labelledby="{title_id}">{heading}{usage}'
            f'<div class="answer">{label_markup}<div class="prose">{markdown(final)}</div>{note_markup}</div>'
            f'{footer}</article>')


def usage_overview(trials):
    rows = []
    for method, (name, _) in STRATEGIES.items():
        runs = [trial for trial in trials.values() if trial["workflow"] == method]
        tokens = sum(trial["tokens"] for trial in runs)
        credits = sum(trial["credits"] for trial in runs)
        rows.append(f'<tr><th scope="row" title="{name}">{method}</th><td>{len(runs)}</td>'
                    f'<td>{tokens:,}</td><td>{credits:.5f}</td></tr>')
    return f'''
<details class="usage-overview">
  <summary>전체 실험 사용량</summary>
  <div class="usage-overview-body">
    <table aria-label="전체 실험 전략별 사용량">
      <thead><tr><th scope="col">전략</th><th scope="col">완료</th><th scope="col">총 토큰</th><th scope="col">예상 크레딧</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    <p>입력·출력 토큰과 번역 호출을 모두 포함합니다. 예상 크레딧은 관측된 캐시와 Codex Standard 공개 단가를 적용한 값입니다.</p>
  </div>
</details>'''


def render_comparison(questions, trials, reviews):
    groups = {}
    cases = []
    for question in questions:
        question_id = question["id"]
        topic = TOPICS.get(question_id, question_id)
        groups.setdefault(question["category"], []).append((question_id, topic))
        for repeat in (1, 2):
            case_id = f"{question_id}-{repeat}"
            cards = "".join(strategy_card(method, trials.get((question_id, repeat, method)), reviews, case_id)
                            for method in STRATEGIES)
            length = {"short": "짧은 답변", "long": "긴 답변"}.get(question["length"], question["length"])
            cases.append(f'''
<section class="case" id="{escape(case_id)}" data-question="{escape(question_id)}" data-repeat="{repeat}"
         aria-labelledby="{escape(case_id)}-title">
  <header class="question">
    <div class="question-meta"><span>{escape(question["category"])}</span><span>{escape(length)}</span></div>
    <h2 id="{escape(case_id)}-title">{escape(topic)}</h2>
    <div class="original-label">한국어 질문</div>
    <div class="prose original">{markdown(question["question"])}</div>
  </header>
  <div class="strategy-grid">{cards}</div>
</section>''')

    nav = []
    options = []
    for category, entries in groups.items():
        nav.append(f'<div class="nav-group"><h3>{escape(category)}</h3><ul>' + "".join(
            f'<li><a data-question-link="{escape(question_id)}" href="#{escape(question_id)}-1">{escape(topic)}</a></li>'
            for question_id, topic in entries
        ) + "</ul></div>")
        options.append(f'<optgroup label="{escape(category)}">' + "".join(
            f'<option value="{escape(question_id)}">{escape(topic)}</option>' for question_id, topic in entries
        ) + "</optgroup>")
    return f'''<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>한국어·영어 답변 비교</title>
  <style>{CSS}</style>
</head>
<body>
  <a class="skip" href="#comparison">답변 비교로 건너뛰기</a>
  <header class="masthead">
    <div class="frame masthead-inner">
      <div><p class="kicker">토큰 효율 실험</p><h1>한국어·영어 답변 비교</h1>
      <p class="intro">같은 질문에 대한 네 전략의 답변과 중간 번역을 확인하세요.</p></div>
      <dl class="counts"><div><dt>질문</dt><dd>{len(questions)}</dd></div><div><dt>반복</dt><dd>2</dd></div>
      <div><dt>완료 답변</dt><dd>{len(trials)}</dd></div></dl>
    </div>
  </header>
  <div class="frame workspace">
    <aside class="sidebar">
      <nav aria-label="질문 목록"><h2>질문 목록</h2>{''.join(nav)}</nav>
      <div class="mobile-select"><label for="question-picker">질문 선택</label>
        <select id="question-picker">{''.join(options)}</select></div>
    </aside>
    <main id="comparison" tabindex="-1">
      <div class="toolbar" hidden>
        <div class="rounds" role="group" aria-label="실험 반복"><button type="button" data-round="1">1회차</button>
          <button type="button" data-round="2">2회차</button></div>
        <p id="current-case" aria-live="polite"></p>
      </div>
      {usage_overview(trials).lstrip()}
      {''.join(cases).lstrip()}
    </main>
  </div>
  <script>{JS}</script>
</body>
</html>'''


CSS = r'''
:root{color-scheme:light;--ink:#16263a;--muted:#485a70;--line:#d8e0eb;--paper:#f2f5f9;--white:#fff;--navy:#132943;--navy-deep:#0e2037;--accent:#245da6;--select:#e3edf9;--blue-text:#174475;--focus:#1d63b0;--gold:#f4cc80;--mono:Consolas,"SFMono-Regular",monospace;--sans:"Pretendard","Noto Sans KR","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:1rem/1.65 var(--sans);overflow-wrap:anywhere}
button,select{font:inherit} button,summary,select{cursor:pointer}
a{color:inherit} :focus-visible{outline:3px solid var(--focus);outline-offset:3px}
[hidden]{display:none!important}
.skip{position:absolute;left:1rem;top:1rem;transform:translateY(-180%);z-index:5;background:var(--white);padding:.7rem 1rem;color:var(--ink)}
.skip:focus{transform:none}
.frame{max-width:1840px;margin:0 auto;padding-inline:clamp(1rem,3.1vw,3.75rem)}
.masthead{background:linear-gradient(105deg,var(--navy-deep),var(--navy));color:var(--white);border-bottom:4px solid #4978af}
.masthead-inner{display:flex;justify-content:space-between;align-items:flex-end;gap:2rem;padding-block:2rem 2.3rem}
.kicker{margin:0;color:var(--gold);font-size:.82rem;font-weight:750;letter-spacing:.1em}
h1{font-weight:800;letter-spacing:-.055em;line-height:1.24;font-size:clamp(1.8rem,3.55vw,3.2rem);margin:.32rem 0 .55rem}
.intro{color:#d8e5f4;margin:0;font-size:.96rem}
.counts{display:flex;flex:0 0 auto;font-variant-numeric:tabular-nums;margin:0}
.counts div{display:flex;flex-direction:column-reverse;gap:.18rem;min-width:5rem;padding-inline:.9rem;border-left:1px solid #526780}
.counts dt{font-size:.78rem;color:#d8e5f4}.counts dd{font-size:1.65rem;font-weight:750;line-height:1.1;margin:0}
.workspace{display:grid;grid-template-columns:13.75rem minmax(0,1fr);gap:1.75rem;padding-block:1.65rem 3rem}
.sidebar{min-width:0}.sidebar nav{position:sticky;top:1rem;max-height:calc(100vh - 2rem);overflow:auto;background:var(--white);border:1px solid var(--line);border-radius:.65rem;padding:1rem .75rem}
.sidebar h2{font-size:1.05rem;margin:0 .55rem .8rem;letter-spacing:-.035em}
.nav-group+.nav-group{border-top:1px solid var(--line);margin-top:.7rem;padding-top:.7rem}
.nav-group h3{font-size:.76rem;color:var(--muted);margin:.1rem .55rem .15rem}
.nav-group ul{list-style:none;margin:0;padding:0}
.nav-group a{display:flex;align-items:center;min-height:44px;padding:.4rem .55rem;text-decoration:none;font-size:.84rem;border-radius:.37rem;border-left:3px solid transparent}
.nav-group a:hover,.nav-group a[aria-current]{background:var(--select);color:var(--blue-text)}
.nav-group a[aria-current]{border-left-color:var(--accent);font-weight:750}
.mobile-select{display:none}
main{min-width:0}
.toolbar{display:flex;justify-content:space-between;align-items:center;gap:.75rem;flex-wrap:wrap;margin-bottom:.8rem}
.rounds{display:inline-flex;background:#e4eaf2;border:1px solid var(--line);border-radius:.5rem;padding:.16rem;gap:.16rem}
.rounds button{border:0;background:transparent;border-radius:.35rem;min-width:4.3rem;min-height:44px;padding:.25rem .65rem;color:var(--muted);font-size:.85rem;font-weight:700}
.rounds button[aria-pressed="true"]{background:var(--navy);color:var(--white)}
.rounds button[aria-pressed="false"]:hover{background:var(--white);color:var(--blue-text)}
button:active,summary:active{filter:brightness(.9)}
#current-case{margin:0;font-size:.83rem;color:var(--muted)}
.usage-overview{margin-bottom:.8rem;background:var(--white);border:1px solid var(--line);border-radius:.5rem;overflow:clip}
.usage-overview-body{border-top:1px solid var(--line);padding:.7rem 1rem .85rem}
.usage-overview table{width:100%;border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}
.usage-overview th,.usage-overview td{border-bottom:1px solid var(--line);padding:.3rem .2rem;text-align:right}
.usage-overview th:first-child{text-align:left}.usage-overview thead{color:var(--muted)}
.usage-overview-body p{margin:.55rem 0 0;color:var(--muted);font-size:.8rem}
.case+.case{margin-top:2.2rem}.enhanced .case{margin-top:0}
.question{background:var(--white);border:1px solid var(--line);border-top:4px solid var(--accent);border-radius:.65rem;padding:1.2rem clamp(1rem,2.4vw,1.8rem) 1.35rem;margin-bottom:1.05rem}
.question-meta{font-size:.78rem;color:var(--blue-text);display:flex;flex-wrap:wrap;gap:.4rem .75rem;font-weight:700}
.question-meta span+span{color:var(--muted);border-left:1px solid var(--line);padding-left:.75rem}
.question h2{margin:.22rem 0 .75rem;font-size:clamp(1.4rem,2.6vw,2rem);line-height:1.28;letter-spacing:-.045em}
.original-label,.answer-label{font-size:.76rem;font-weight:800;letter-spacing:.015em;color:var(--muted)}
.original{margin-top:.38rem;max-width:95ch}
.strategy-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.9rem;align-items:start}
.card{min-width:0;background:var(--white);border:1px solid var(--line);border-radius:.65rem;overflow:clip;--strategy-bg:#e8edf4;--strategy-ink:#354b64}
.card[data-strategy="B"]{--strategy-bg:#e3edf9;--strategy-ink:#173f71}
.card[data-strategy="C1"]{--strategy-bg:#efe9f9;--strategy-ink:#59407b}
.card[data-strategy="C2"]{--strategy-bg:#e1f2ee;--strategy-ink:#176052}
.card-head{padding:.9rem 1rem .8rem;border-bottom:1px solid var(--line);background:#f9fbfd;min-height:6.45rem}
.card-title{display:flex;align-items:center;gap:.62rem}
.strategy-code{display:grid;place-items:center;min-width:2rem;height:2rem;padding-inline:.28rem;background:var(--strategy-bg);color:var(--strategy-ink);font:700 .8rem var(--mono);border-radius:.34rem}
.card h3{margin:0;font-size:1rem;letter-spacing:-.035em;line-height:1.35}
.card-head p{margin:.4rem 0 0;color:var(--muted);font-size:.76rem;line-height:1.45}
.trial-usage{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem;margin:0;padding:.65rem 1rem;border-bottom:1px solid var(--line);background:#f6f8fc;font-variant-numeric:tabular-nums}
.trial-usage div+div{border-left:1px solid var(--line);padding-left:.6rem}
.trial-usage dt{color:var(--muted);font-size:.75rem;font-weight:650}
.trial-usage dd{margin:.05rem 0 0;color:var(--navy);font-size:1rem;font-weight:750;line-height:1.35}
.answer,.unavailable{padding:.88rem 1rem 1rem}
.answer-label{display:flex;justify-content:space-between;align-items:center;gap:.4rem;flex-wrap:wrap;margin-bottom:.55rem}
.quality{display:inline-block;border-radius:.3rem;padding:.13rem .4rem;font-size:.71rem;line-height:1.45;background:#edf1f6;color:var(--muted)}
.quality.pass{background:#e4f2ea;color:#275a3c}.quality.fail{background:#f9ead9;color:#7c3911}
.review-note{margin:.85rem 0 0;border-left:3px solid #b56c36;padding:.33rem .55rem;background:#fff5e9;color:#673614;font-size:.78rem}
.intermediates{border-top:1px solid var(--line);background:#f7f9fc}
details+details{border-top:1px solid var(--line)}
summary{list-style:none;display:flex;align-items:center;justify-content:space-between;gap:.6rem;min-height:44px;padding:.48rem 1rem;color:var(--blue-text);font-size:.85rem;font-weight:740}
summary::-webkit-details-marker{display:none}summary::after{content:"+";font:700 1rem var(--mono)}
details[open]>summary::after{content:"−"} summary:hover{background:var(--select)}
summary:focus-visible{outline-offset:-4px}
.intermediate{padding:.72rem 1rem 1rem;border-top:1px solid var(--line)}
.prose{font-size:.92rem;line-height:1.7;word-break:keep-all}.prose.original{font-size:1rem}
.prose p,.prose ul,.prose ol,.prose pre,.prose h4,.prose h5,.prose h6,.table-scroll{margin:0 0 .7rem}
.prose li+li{margin-top:.23rem}.prose ol,.prose ul{padding-left:1.45rem}
.prose :last-child{margin-bottom:0}.prose h4,.prose h5,.prose h6{font-size:.97rem;line-height:1.4}
.prose code{font:.88em/1.55 var(--mono);background:#e9eff6;padding:.12em .28em;border-radius:.2rem;color:#173d68}
.prose pre,.table-scroll{max-width:100%;overflow:auto;border-radius:.35rem;border:1px solid var(--line)}
.prose pre{background:#edf2f8;padding:.65rem .75rem}.prose pre code{padding:0;background:transparent;overflow-wrap:normal}
.prose table{border-collapse:collapse;width:100%;font-size:.83rem;line-height:1.5}
.prose th,.prose td{text-align:left;padding:.35rem .45rem;border-bottom:1px solid var(--line);vertical-align:top;min-width:3rem}
.prose th{background:#e9eff6;color:var(--navy)}.prose tr:last-child td{border-bottom:0}
@media(min-width:1460px){.strategy-grid{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:900px){.workspace{grid-template-columns:1fr;gap:.9rem}.enhanced .sidebar nav{display:none}.enhanced .mobile-select{display:flex;align-items:center;gap:.6rem}.mobile-select label{font-size:.86rem;font-weight:750;white-space:nowrap}.mobile-select select{width:100%;min-width:0;min-height:44px;background:var(--white);color:var(--ink);border:1px solid #9dacc0;border-radius:.4rem;padding:.25rem .5rem}}
@media(max-width:610px){.masthead-inner{display:block;padding-block:1.35rem 1.25rem}.counts{margin-top:1rem}.counts div{min-width:4.75rem}.counts dd{font-size:1.35rem}.workspace{padding-top:1rem}.strategy-grid{grid-template-columns:minmax(0,1fr)}.toolbar{justify-content:space-between}.question{padding-block:.9rem 1rem}}
'''


JS = r'''
(() => {
  const cases = [...document.querySelectorAll('.case')];
  if (!cases.length) return;
  const links = [...document.querySelectorAll('[data-question-link]')];
  const roundButtons = [...document.querySelectorAll('[data-round]')];
  const picker = document.querySelector('#question-picker');
  let active = cases[0];
  const show = (target) => {
    active = target;
    cases.forEach((section) => { section.hidden = section !== active; });
    const {question, repeat} = active.dataset;
    picker.value = question;
    for (const link of links) {
      link.hash = `${link.dataset.questionLink}-${repeat}`;
      if (link.dataset.questionLink === question) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    roundButtons.forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.round === repeat)));
    document.querySelector('#current-case').textContent = `${active.querySelector('h2').textContent} · ${repeat}회차`;
  };
  const navigate = (question, repeat) => {
    const target = document.getElementById(`${question}-${repeat}`);
    if (!target || target === active) return;
    window.history.pushState(null, '', `#${target.id}`);
    show(target);
    const toolbarTop = document.querySelector('.toolbar').getBoundingClientRect().top;
    if (toolbarTop < 0) window.scrollBy({top: toolbarTop - 16});
  };
  const fromHash = () => show(cases.find((section) => `#${section.id}` === location.hash) || cases[0]);
  links.forEach((link) => link.addEventListener('click', (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(link.dataset.questionLink, active.dataset.repeat);
  }));
  roundButtons.forEach((button) => button.addEventListener('click', () => navigate(active.dataset.question, button.dataset.round)));
  picker.addEventListener('change', () => navigate(picker.value, active.dataset.repeat));
  window.addEventListener('hashchange', fromHash);
  window.addEventListener('popstate', fromHash);
  document.documentElement.classList.add('enhanced');
  document.querySelector('.toolbar').hidden = false;
  fromHash();
})();
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "standard")
    args = parser.parse_args()
    event_path = args.run_dir / "events.jsonl"
    if not event_path.is_file():
        parser.error(f"Missing experiment log: {event_path}")
    trials = completed_trials(read_jsonl(event_path))
    review_path = args.run_dir / "quality-review.json"
    review_rows = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else []
    reviews = {row["review_id"]: row for row in review_rows}
    output = args.run_dir / "comparison.html"
    output.write_text(render_comparison(load_questions(), trials, reviews), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
