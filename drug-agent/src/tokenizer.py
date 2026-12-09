"""한국어 토큰화 (kiwi 형태소 분석). 조사·어미·문장부호는 버리고 내용어만 남긴다."""
from functools import lru_cache

KEEP = {"NNG", "NNP", "NR", "NP", "VV", "VA", "XR", "MAG", "SL", "SH", "SN"}
_kiwi = None


def kiwi():
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi  # 처음 쓸 때 불러옴 (제품 이름 찾기·DUR만 쓰는 Kaggle 실행에는 필요 없음)
        _kiwi = Kiwi()
    return _kiwi


@lru_cache(maxsize=4096)
def tokenize(text):
    return tuple(t.form.lower() for t in kiwi().tokenize(text) if t.tag.split("-")[0] in KEEP)


def tokenize_many(texts):
    return [tuple(t.form.lower() for t in toks if t.tag.split("-")[0] in KEEP)
            for toks in kiwi().tokenize(texts)]
