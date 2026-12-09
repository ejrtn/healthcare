"""e약은요 원본(data/raw/easy) → 검색용 조각(data/processed/chunks.jsonl).

조각 = 제품 1개 × 항목 1개 (효능, 사용법, 주의사항 경고, 주의사항, 상호작용, 부작용, 보관법).
- 같은 품목번호가 여러 번 온 13건은 내용이 완전히 같아서 하나만 남긴다.
- 공백 정리만 한다 (\xa0 → 공백, 빈 줄 정리). 문장은 바꾸지 않는다.
- text_hash: 정리한 본문의 해시. 복제약끼리 문구가 같으면 같은 값 → '같은 내용' 채점에 쓴다.

  python src/corpus.py
"""
import glob
import hashlib
import json
import os
import re

from datago import ROOT, unwrap

SECTIONS = [  # (원본 필드, 한글 이름)
    ("efcyQesitm", "효능"),
    ("useMethodQesitm", "사용법"),
    ("atpnWarnQesitm", "경고"),
    ("atpnQesitm", "주의사항"),
    ("intrcQesitm", "상호작용"),
    ("seQesitm", "부작용"),
    ("depositMethodQesitm", "보관법"),
]
RAW = os.path.join(ROOT, "data", "raw", "easy")
OUT = os.path.join(ROOT, "data", "processed", "chunks.jsonl")


def clean(text):
    text = (text or "").replace("\xa0", " ").replace("\r", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def text_hash(text):
    return hashlib.sha1(re.sub(r"\s+", " ", text).encode("utf-8")).hexdigest()[:16]


def load_raw():
    items = []
    for path in sorted(glob.glob(os.path.join(RAW, "page_*.json"))):
        with open(path, encoding="utf-8") as f:
            body = json.load(f)["body"]
        items += unwrap(body["items"])
    return items


def build():
    seen, chunks = set(), []
    for it in load_raw():
        seq = it["itemSeq"]
        if seq in seen:
            continue
        seen.add(seq)
        for field, ko in SECTIONS:
            text = clean(it.get(field))
            if not text:
                continue
            chunks.append({"chunk_id": f"{seq}:{field}", "item_seq": seq, "item_name": it["itemName"].strip(),
                           "entp_name": (it.get("entpName") or "").strip(), "section": ko,
                           "text": text, "text_hash": text_hash(text)})
    return chunks, len(seen)


def load_chunks(path=OUT):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    chunks, n_items = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"제품 {n_items}개 → 조각 {len(chunks)}개, 고유 문구 {len({c['text_hash'] for c in chunks})}개 → {OUT}")
