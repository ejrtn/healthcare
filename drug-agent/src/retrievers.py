"""검색기. 모두 search(query, k) → [(chunk 인덱스, 점수), ...] 를 돌려준다."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from tokenizer import tokenize, tokenize_many


def doc_text(chunk):
    """검색 대상 문자열: 제품명 + 항목명 + 본문."""
    return f"{chunk['item_name']} {chunk['section']}\n{chunk['text']}"


_NON_WORD = re.compile(r"[^0-9a-z가-힣]+")


def char_ngrams(text, n=2):
    """공백·기호를 지운 뒤 n글자씩 겹쳐 자르기. 제품명을 줄여 불러도 대부분 겹친다."""
    s = _NON_WORD.sub("", text.lower())
    return tuple(s[i:i + n] for i in range(len(s) - n + 1))


class BM25:
    """analyzer: 'kiwi'(형태소) 또는 'char2'/'char3'(글자 n-gram)."""
    name = "bm25"

    def __init__(self, chunks, k1=1.5, b=0.75, analyzer="kiwi", field=doc_text):
        self.k1, self.b = k1, b
        if analyzer == "kiwi":
            self.analyze = tokenize
            docs = tokenize_many([field(c) for c in chunks])
        else:
            n = int(analyzer[-1])
            self.analyze = lambda t: char_ngrams(t, n)
            docs = [char_ngrams(field(c), n) for c in chunks]
        self.n = len(docs)
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean())
        self.postings = defaultdict(list)  # 단어 → [(문서, 빈도)]
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query):
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for term in set(self.analyze(query)):
            if term not in self.postings:
                continue
            idx, tf = zip(*self.postings[term])
            idx, tf = np.array(idx), np.array(tf, dtype=np.float32)
            s[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return s

    def search(self, query, k=10):
        return top_k(self.scores(query), k)


def top_k(s, k):
    top = np.argpartition(-s, k)[:k]
    top = top[np.argsort(-s[top])]
    return [(int(i), float(s[i])) for i in top]


class RRF:
    """여러 검색기의 순위를 합친다: 점수 = Σ 1/(c + 순위)."""
    def __init__(self, parts, c=60, depth=100):
        self.parts, self.c, self.depth = parts, c, depth

    def search(self, query, k=10):
        acc = defaultdict(float)
        for p in self.parts:
            for r, (i, _) in enumerate(p.search(query, self.depth), 1):
                acc[i] += 1 / (self.c + r)
        return sorted(acc.items(), key=lambda x: -x[1])[:k]


def name_core(name):
    """제품명에서 괄호·대괄호 내용(성분명, 수출명, 1회용 등)을 뺀 핵심 이름 (소문자, 기호 제거)."""
    prev = None
    while prev != name:  # 중첩 괄호 대비
        prev, name = name, re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", name)
    return _NON_WORD.sub("", name.lower())


def text_only(chunk):
    return chunk["text"]


class TwoStage:
    """① 제품명만 글자 n-gram으로 검색해 제품 후보를 고르고
    ② 그 제품들의 조각을 본문 내용(형태소 BM25, 제품명 제외)으로 정렬한다.
    section_prior: 질문 → {항목: 가산점} 함수 (없으면 내용 점수만)."""

    def __init__(self, chunks, n_products=2, section_prior=None, prior_weight=1.0):
        self.chunks = chunks
        self.n_products = n_products
        self.section_prior, self.prior_weight = section_prior, prior_weight
        self.items = sorted({c["item_seq"] for c in chunks})
        names = {c["item_seq"]: c["item_name"] for c in chunks}
        self.cores = [name_core(names[s]) for s in self.items]
        self.names = BM25([{"name": n} for n in self.cores], analyzer="char2", field=lambda d: d["name"])
        self.by_item = defaultdict(list)
        for i, c in enumerate(chunks):
            self.by_item[c["item_seq"]].append(i)
        self._content = None  # 본문 BM25는 search()에서 처음 쓸 때 만든다 (제품 찾기만 할 때는 형태소 분석기가 필요 없음)

    @property
    def content(self):
        if self._content is None:
            self._content = BM25(self.chunks, analyzer="kiwi", field=text_only)
        return self._content

    def find_products(self, query, n):
        """질문에 핵심 이름이 통째로 들어 있는 제품을 먼저(긴 이름 우선), 나머지는 글자 n-gram 점수 순."""
        q = _NON_WORD.sub("", query.lower())
        s = self.names.scores(query)
        exact = np.array([len(c) if len(c) >= 3 and c in q else 0 for c in self.cores], dtype=np.float32)
        return [self.items[i] for i, _ in top_k(s + 1000 * exact, n)]

    def search(self, query, k=10):
        products = self.find_products(query, self.n_products)
        content = self.content.scores(query)
        prior = self.section_prior(query) if self.section_prior else {}
        out = []
        for rank, seq in enumerate(products):
            cand = self.by_item[seq]
            sc = [(i, float(content[i]) + self.prior_weight * prior.get(self.chunks[i]["section"], 0.0)) for i in cand]
            sc.sort(key=lambda x: -x[1])
            out += [(i, s - 1000 * rank) for i, s in sc]  # 1순위 제품의 조각을 먼저
        return out[:k]
