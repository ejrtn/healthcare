"""공공데이터포털(식약처) API 호출 공통 코드.

인증키는 환경 변수 DATA_GO_KR_KEY, 없으면 drug-agent/.env 의 DATA_GO_KR_KEY= 줄에서 읽는다.
키는 코드·로그·커밋 어디에도 남기지 않는다 (오류 메시지에서도 가린다).
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = "https://apis.data.go.kr/1471000"

ENDPOINTS = {
    # e약은요: 일반의약품 효능·사용법·주의사항·상호작용·부작용·보관법 (RAG 문서)
    "easy": "DrbEasyDrugInfoService/getDrbEasyDrugList",
    # DUR 품목정보 (Agent 도구)
    "dur_list": "DURPrdlstInfoService03/getDurPrdlstInfoList03",       # 품목별 DUR 유형 목록
    "dur_combo": "DURPrdlstInfoService03/getUsjntTabooInfoList03",     # 병용금기 (제품×제품, 79만 건 — 수집 안 함)
    # DUR 성분정보 (Agent 도구)
    "ingr_combo": "DURIrdntInfoService03/getUsjntTabooInfoList02",     # 성분×성분 병용금기
}


def load_key():
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        path = os.path.join(ROOT, ".env")
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                for line in f:
                    name, _, value = line.strip().partition("=")
                    if name.strip() == "DATA_GO_KR_KEY":
                        key = value.strip().strip('"').strip("'")
    if not key:
        raise SystemExit("인증키가 없습니다. 환경 변수 DATA_GO_KR_KEY 또는 drug-agent/.env 에 넣어 주세요.")
    # 포털의 'Encoding' 키(이미 %로 인코딩됨)를 넣어도 두 번 인코딩되지 않게 풀어 둔다
    return urllib.parse.unquote(key)


class ApiError(RuntimeError):
    pass


def unwrap(items):
    """DUR 성분정보처럼 [{"item": {...}}, ...] 로 한 번 더 감싼 응답을 [{...}, ...] 로."""
    return [it["item"] if isinstance(it, dict) and set(it) == {"item"} else it for it in items]


MAX_ROWS = 500  # numOfRows 상한 (포털 응답: "numOfRows maximum is =[500]")


def call(name, params, key, retries=3, timeout=30, return_raw=False):
    """API 한 번 호출 → (items 리스트, totalCount). return_raw=True면 받은 응답 문자열도 함께."""
    query = urllib.parse.urlencode({"serviceKey": key, "type": "json", **params})
    url = f"{BASE}/{ENDPOINTS[name]}?{query}"
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                raw = r.read().decode("utf-8")
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise ApiError(f"{name}: HTTP {e.code} {body}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    else:
        raise ApiError(f"{name}: 연결 실패 {type(last).__name__}")
    try:
        data = json.loads(raw)
    except ValueError:
        raise ApiError(f"{name}: JSON이 아닌 응답 {raw[:300]}") from None
    if "OpenAPI_ServiceResponse" in data:  # 키·호출량 오류
        h = data["OpenAPI_ServiceResponse"]["cmmMsgHeader"]
        raise ApiError(f"{name}: {h.get('errMsg')} ({h.get('returnAuthMsg')})")
    header, body = data.get("header", {}), data.get("body", {})
    if header.get("resultCode") not in ("00", None):
        raise ApiError(f"{name}: {header.get('resultCode')} {header.get('resultMsg')}")
    items = body.get("items") or []
    if isinstance(items, dict):  # 서비스에 따라 {"item": [...]} 형태
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    items = unwrap(items)
    total = int(body.get("totalCount", 0))
    return (items, total, raw) if return_raw else (items, total)
