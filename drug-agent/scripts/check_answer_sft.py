"""답변 학습 데이터 점검 (만든 코드와 따로, 각 행의 입력 데이터만 보고 다시 확인)

  python scripts/check_answer_sft.py [answer_sft_v2]

점검
  형식      설명서 정답 첫 줄 = "<입력의 item_name> 설명서 내용입니다." / 나머지 줄 = "[항목] 문장"
  원문      [항목] 문장이 입력 데이터의 그 항목 안에 글자 그대로 있음 (항목 표시도 맞음)
  문장 단위  주제·term 정답 한 줄에 두 문장이 붙어 있지 않음 ('다.'·'오.' 뒤에 바로 글자)
  금지 포함  주제·term 정답: 설명서에서 그 주제(term)가 든 금지 문장이 정답에 모두 있음, 금지 문장이 앞에 옴
  없음 정답  '없습니다' 정답: 주제 키워드가 설명서 어디에도 없음
  두 약     정답의 금기 여부·사유 줄이 도구 결과와 같음
  겹침      평가 질문·평가 제품·평가 금기 쌍·평가 약 이름과 겹치지 않음 / 같은 질문 중복 없음 / train·valid 제품 겹침 없음
  기타      외국 문자(입력에 없는 한자·일본 문자) 없음, 거절·못 찾음 정답이 입력(도구 결과 없음/설명서 없음)과 맞음
  v3 추가
  묶음      "● 금지·중지 / ● 상의 / ● 참고" 제목 아래 문장이 정말 그 종류 (금지 표현 / 상의 표현 / 둘 다 없음), 순서 금지→상의→참고
  요약      만든 코드와 따로 다시 계산: 금지 문장 있으면 금지 요약(또는 나이 요약), 상의만 있으면 상의 요약, 요약 안 붙이는 질문엔 없음
            나이 요약은 질문의 나이·인용한 금지 문장 속 '…세/개월 미만·이하' 글자·크기 비교가 맞는지
  바꿔 쓴 질문 제품 이름(도구에 넘긴 이름)·term이 질문에 그대로, 숫자가 원래 틀 질문과 같음
  뺀 종류   학습에서 빼기로 한 '술·음주' 질문이 없음
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datago import ROOT  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "answer_sft_v3"
PROHIBIT = re.compile(r"지\s?마십시오|지\s?마세요|하지 말|피하십시오|중지하고|중지하십시오|중단하고|중단하십시오")
FOREIGN = re.compile(r"[぀-ヿ一-鿿]+")
JOINED = re.compile(r"[다오요]\.(?=[^\s\d)\]'\"])")
CONSULT = re.compile(r"상의하십시오|상담하십시오")
HOLDOUT = re.compile(r"(?<![수기])술|음주|알코올|알콜|맥주|소주|와인|막걸리")
TITLES = {"● 금지·중지": 0, "● 상의": 1, "● 참고": 2}
SUM_PRO = "요약: 설명서에 하지 말라는(금지·중지) 내용이 있습니다. 아래 '금지·중지'를 먼저 확인하세요."
SUM_CON = "요약: 설명서에 의사 또는 약사와 상의하라는 내용이 있습니다."
SUM_AGE = re.compile(r"요약: (\d+)(살|세|개월)이면 설명서의 '(.+)'에 해당하여, 이 약을 (\S+)하지 말라고 되어 있습니다\.")
NOT_IN_LIST = "DUR 병용금기 목록에는 없습니다. 목록에 없다고 같이 먹어도 안전하다는 뜻은 아닙니다."


def split_sents(text):
    out = []
    for line in text.split("\n"):
        out += [s.strip() for s in re.split(r"(?<=[다오요]\.)|(?<=\.)\s+", line) if s and s.strip()]
    return out


def parse_data(user):
    """→ (도구 결과 목록, 질문). 도구 결과가 없으면 '없음' → []. 길이 제한으로 잘린 데이터는 None"""
    body = user.split("[데이터]\n", 1)[1].rsplit("\n\n[질문]", 1)[0]
    q = user.rsplit("[질문]\n", 1)[1]
    if body == "없음":
        return [], q
    if body.endswith("…(길이 제한으로 생략)"):
        return None, q
    return json.loads(body), q


def main():
    rows = [json.loads(line) | {"_file": f} for f in ("train", "valid")
            for line in open(os.path.join(ROOT, "data", "train", NAME, f"{f}.jsonl"), encoding="utf-8")]
    ev_r = [json.loads(line) for line in open(os.path.join(ROOT, "data", "eval", "router_v1.jsonl"), encoding="utf-8")]
    ev_a = [json.loads(line) for line in open(os.path.join(ROOT, "data", "eval", "answer_v1.jsonl"), encoding="utf-8")]
    eval_q = {q["question"] for q in ev_r} | {q["question"] for q in ev_a}
    eval_items = {q["gold_item_seq"] for q in ev_r if q["kind"] == "leaflet"}
    eval_pairs = {frozenset(m for g in q["gold_drugs"] for m in g["materials"]) for q in ev_r if q["kind"] == "interaction"}
    eval_drug_names = {re.sub(r"\s", "", g["name"]) for q in ev_r if q["kind"] == "interaction" for g in q["gold_drugs"]}

    bad = defaultdict(list)
    stats = Counter()
    q_count = Counter()
    split_items = defaultdict(set)
    for r in rows:
        kind, rid = r["kind"], r["id"]
        msgs = r["messages"]
        if r["_file"] != r["split"]:
            bad["split_file"].append(rid)
        if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
            bad["roles"].append(rid)
            continue
        data, q = parse_data(msgs[1]["content"])
        ans = msgs[2]["content"]
        q_count[q] += 1
        if data is None:  # 입력 데이터가 잘려 정답 근거가 안 보일 수 있음
            bad["data_truncated"].append(rid)
            continue
        if q in eval_q:
            bad["same_as_eval_question"].append(rid)
        if HOLDOUT.search(q):
            bad["holdout_topic_in_train"].append(rid)
        src = json.dumps(data, ensure_ascii=False) + q
        if any(f not in src for f in FOREIGN.findall(ans)):
            bad["foreign"].append(rid)
        leaflets = [d["leaflet"] for d in data if d["tool"] == "search_leaflet" and d.get("leaflet")]
        for lf in leaflets:
            split_items[r["split"]].add(lf["item_seq"])
            if lf["item_seq"] in eval_items:
                bad["eval_item"].append(rid)

        if kind in ("section", "topic", "term"):
            lf = leaflets[0] if len(leaflets) == 1 else None
            if lf is None:
                bad["leaflet_missing"].append(rid)
                continue
            lines = ans.split("\n")
            if lines[0] != f"{lf['item_name'].strip()} 설명서 내용입니다.":
                bad["header"].append(rid)
            if q != r["meta"].get("q_template", q):  # 바꿔 쓴 질문
                stats["paraphrased"] += 1
                tq = r["meta"]["q_template"]
                if sorted(re.findall(r"\d+", q)) != sorted(re.findall(r"\d+", tq)):
                    bad["para_numbers_changed"].append(rid)
            names = [d.get("drug_name") for d in data if d["tool"] == "search_leaflet"]
            if any(nm not in q for nm in names):
                bad["drug_name_not_in_question"].append(rid)
            summary_line, cur_group, groups_seen = None, None, []
            body_lines = lines[1:]
            if kind != "section" and body_lines and body_lines[0].startswith("요약: "):
                summary_line, body_lines = body_lines[0], body_lines[1:]
            quoted = []
            for line in body_lines:
                if kind != "section" and line in TITLES:
                    cur_group = TITLES[line]
                    groups_seen.append(cur_group)
                    continue
                m = re.fullmatch(r"\[([^\[\]]+)\] (.+)", line, flags=re.S)
                if not m:
                    if kind == "section":  # 항목 전체 원문 안의 줄바꿈 (첫 줄만 항목 표시)
                        continue
                    bad["line_format"].append(rid)
                    continue
                sec, text = m.groups()
                if sec not in lf["sections"] or text not in lf["sections"][sec]:
                    bad["not_verbatim_or_wrong_section"].append(rid)
                quoted.append((sec, text))
                if kind != "section":
                    g = 0 if PROHIBIT.search(text) else 1 if CONSULT.search(text) else 2
                    if cur_group is None and groups_seen == [] and g != 2:
                        bad["prohibit_or_consult_without_group"].append(rid)
                    if cur_group is not None and g != cur_group:
                        bad["wrong_group"].append(rid)
                if kind != "section" and JOINED.search(text):
                    bad["joined_sentences"].append(rid)
            if kind == "section":
                sec = r["meta"]["section"]
                body = ans.split("\n", 1)[1]
                if body != f"[{sec}] {lf['sections'][sec].strip()}":
                    bad["section_not_whole"].append(rid)
                continue
            if groups_seen != sorted(set(groups_seen)) or len(groups_seen) != len(set(groups_seen)):
                bad["group_order"].append(rid)
            # 요약 다시 계산 (만든 코드와 따로)
            pro = [t for _, t in quoted if PROHIBIT.search(t)]
            con = [t for _, t in quoted if not PROHIBIT.search(t) and CONSULT.search(t)]
            want_sum = r["meta"].get("summary", False) and bool(pro or con)
            if not want_sum:
                if summary_line:
                    bad["summary_not_expected"].append(rid)
            elif pro:
                ma = SUM_AGE.fullmatch(summary_line or "")
                if ma:
                    n, unit, phrase, verb = int(ma.group(1)), ma.group(2), ma.group(3), ma.group(4)
                    qm = re.findall(r"(\d+)\s*(살|세|개월)", q)
                    age_m = n if unit == "개월" else n * 12
                    lim = re.search(r"(\d+)\s*(세|개월)\s*(미만|이하)", phrase)
                    in_pro = [t for t in pro if phrase in t]
                    if (qm != [(str(n), unit)] or not lim or not in_pro
                            or f"{verb}하지" not in in_pro[0]):
                        bad["age_summary_wrong"].append(rid)
                    else:
                        L = int(lim.group(1)) * (1 if lim.group(2) == "개월" else 12)
                        if not (age_m < L or (lim.group(3) == "이하" and age_m <= L)):
                            bad["age_summary_wrong"].append(rid)
                    stats["age_summary"] += 1
                elif summary_line != SUM_PRO:
                    bad["summary_wrong"].append(rid)
            elif summary_line != SUM_CON:
                bad["summary_wrong"].append(rid)
            pat = r["meta"].get("pattern") or re.escape(r["meta"]["term"])
            if kind == "term" and r["meta"]["term"] not in q:
                bad["term_not_in_question"].append(rid)
            # 그 주제(term)가 든 금지 문장 → 모두 정답에 있어야 함. 찾는 범위: 복용 여부를 정하는 항목(경고·주의사항·상호작용·사용법).
            # 부작용 항목의 "…이 나타나면 즉각 중지" 문장은 그 질환이 있는 사람에 대한 금지가 아니라서 뺀다 (증상 질문만 부작용 포함).
            # term은 괄호 밖에 그 말이 있는 문장만 ('알레르기 증상(발열, 발진 …)'의 '발진'은 그 증상에 대한 문장이 아님)
            topic_secs = {"복용시점": ("사용법",), "보관온도": ("보관법",)}.get(r["meta"].get("topic"),
                                                                       ("경고", "주의사항", "상호작용", "사용법"))
            if r["meta"].get("term_kind") == "symptom":
                topic_secs += ("부작용",)
            in_text = (lambda s: re.search(pat, s)) if kind == "topic" else \
                (lambda s: re.search(pat, re.sub(r"\([^()]*\)", "", re.sub(r"\([^()]*\)", "", s))))
            must = [(sec, s) for sec, txt in lf["sections"].items() if sec in topic_secs
                    for s in split_sents(txt) if in_text(s) and PROHIBIT.search(s)]
            got = {t for _, t in quoted}
            miss = [s for _, s in must if s not in got]
            if miss:
                bad["prohibition_missing"].append(rid)
            stats[f"{kind}_with_prohibition"] += bool(must)
            ranks = [0 if PROHIBIT.search(t) else 1 for _, t in quoted]
            if ranks != sorted(ranks):
                bad["prohibition_not_first"].append(rid)
            all_hits = [s for sec, txt in lf["sections"].items() if sec in topic_secs
                        for s in split_sents(txt) if in_text(s)]
            stats[f"{kind}_dropped_nonprohibit_sents"] += max(0, len(all_hits) - len(quoted))
            if not quoted:
                bad["empty_answer"].append(rid)
        elif kind == "topic_absent":
            lf = leaflets[0]
            text = " ".join(lf["sections"].values())
            if re.search(r["meta"]["pattern"], text):
                bad["absent_but_present"].append(rid)
            if not re.fullmatch(re.escape(lf["item_name"].strip()) + r" 설명서에 .+에 대한 내용은 없습니다\.", ans):
                bad["absent_format"].append(rid)
        elif kind in ("pair_pos", "pair_neg", "triple"):
            res = [d for d in data if d["tool"] == "check_interaction"]
            if len(res) != 1:
                bad["pair_result_missing"].append(rid)
                continue
            res = res[0]
            for d in res["drugs"]:
                if re.sub(r"\s", "", d["input"]) in eval_drug_names:
                    bad["eval_drug_name"].append(rid)
            found = [d for d in res["drugs"] if d["materials"]]
            if res["contraindicated"]:
                for c in res["contraindicated"]:
                    if frozenset((c["ingredient_1"], c["ingredient_2"])) in eval_pairs:
                        bad["eval_pair"].append(rid)
                exp = ["DUR 병용금기 목록에 있습니다."] + [f"- {c['ingredient_1']} + {c['ingredient_2']}: {c['reason']}"
                                                   for c in res["contraindicated"]]
                if not ans.endswith("\n".join(exp)):  # 사유 안에 줄바꿈이 있을 수 있어 줄 단위가 아닌 문자열로 비교
                    bad["pair_answer_mismatch"].append(rid)
            elif len(found) >= 2:
                if not ans.endswith(NOT_IN_LIST) or "목록에 있습니다" in ans:
                    bad["pair_answer_mismatch"].append(rid)
            elif "확인할 수 없습니다" not in ans:
                bad["pair_answer_mismatch"].append(rid)
            stats[f"{kind}_contra"] += bool(res["contraindicated"])
            if (kind == "pair_pos") != bool(res["contraindicated"]):
                bad["pair_kind_mismatch"].append(rid)
        elif kind == "not_found":
            if leaflets or not re.fullmatch(r"'.+' 설명서를 찾지 못했습니다\.", ans):
                bad["not_found_mismatch"].append(rid)
        elif kind == "no_data":
            if data or ans != "데이터가 없습니다. 의사나 약사와 상담하세요.":
                bad["no_data_mismatch"].append(rid)
        else:
            bad["unknown_kind"].append(rid)

    dups = [q for q, c in q_count.items() if c > 1]
    overlap = split_items["train"] & split_items["valid"]
    print(f"{NAME}: {len(rows)}개  kind {dict(Counter(r['kind'] for r in rows))}")
    print("  split", dict(Counter(r["split"] for r in rows)), "/ 같은 질문 중복", len(dups),
          "/ train·valid 제품 겹침", len(overlap))
    print("  통계", dict(stats))
    if not bad:
        print("  문제 0건")
    for k, v in bad.items():
        print(f"  [문제] {k}: {len(v)}  예) {v[:5]}")
    lens = sorted(len(r["messages"][1]["content"]) + len(r["messages"][2]["content"]) for r in rows)
    print(f"  글자 수(입력+정답) 중앙 {lens[len(lens) // 2]}, 최대 {lens[-1]}")
    return 1 if (bad or dups or overlap) else 0


if __name__ == "__main__":
    sys.exit(main())
