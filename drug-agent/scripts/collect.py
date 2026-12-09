"""원본 수집: API 응답을 페이지별로 '받은 그대로' data/raw/<이름>/ 에 저장한다.

  python scripts/collect.py easy dur_list

- 이미 받은 페이지는 건너뛴다 (중간에 끊겨도 다시 실행하면 이어서 받음).
- 원본은 고치지 않는다. 정리·가공은 data/processed/ 에 따로 다시 만든다.
- manifest.json 에 전체 건수, 페이지 수, 받은 시각을 남긴다.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from datago import MAX_ROWS, ROOT, ApiError, call, load_key, unwrap  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")


def collect(name, key, rows=MAX_ROWS, pause=0.3):
    out = os.path.join(RAW, name)
    os.makedirs(out, exist_ok=True)
    _, total = call(name, {"numOfRows": 1}, key)
    pages = math.ceil(total / rows)
    print(f"[{name}] 전체 {total}건, {pages}페이지")
    got = 0
    for p in range(1, pages + 1):
        path = os.path.join(out, f"page_{p:04d}.json")
        if os.path.exists(path):
            continue
        items, _, raw = call(name, {"numOfRows": rows, "pageNo": p}, key, return_raw=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(raw)
        got += 1
        print(f"  page {p}/{pages}: {len(items)}건")
        time.sleep(pause)
    n = 0
    for fn in sorted(os.listdir(out)):
        if fn.startswith("page_"):
            items, _ = _items_of(os.path.join(out, fn))
            n += len(items)
    manifest = {"api": name, "total_count": total, "rows_per_page": rows, "pages": pages,
                "items_saved": n, "collected_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[{name}] 새로 받은 페이지 {got}, 저장된 건수 {n}/{total}")
    if n != total:
        print(f"  ! 건수가 다릅니다 ({n} vs {total}). 다시 실행하거나 확인이 필요합니다.")


def _items_of(path):
    with open(path, encoding="utf-8") as f:
        body = json.load(f)["body"]
    items = body.get("items") or []
    if isinstance(items, dict):
        items = items.get("item", [])
    return unwrap(items if isinstance(items, list) else [items]), body.get("totalCount")


def main():
    names = sys.argv[1:] or ["easy", "dur_list"]
    key = load_key()
    for name in names:
        try:
            collect(name, key)
        except ApiError as e:
            print(f"[{name}] 실패: {e}")


if __name__ == "__main__":
    main()
