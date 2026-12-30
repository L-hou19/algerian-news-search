"""
Step 4b - Ranked Retrieval: TF-IDF + cosine similarity, and BM25
------------------------------------------------------------------
Both methods run on the inverted index built by indexer.py.

TF-IDF (vector space model)
    weight(t, d)  = (1 + ln tf(t,d)) * idf(t)
    idf(t)        = ln((1 + N) / (1 + df(t))) + 1          (smoothed, never 0)
    score(q, d)   = cosine(q, d) = sum_t w(t,q) * w(t,d) / (|q| * |d|)
    The query vector uses the same weighting; query terms unknown to the
    index are ignored.

BM25 (probabilistic model)
    idf(t)        = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(q, d)   = sum_t idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    Defaults k1 = 1.5, b = 0.75 (tunable: --k1 --b). Each distinct query term
    counts once.

The query goes through the SAME preprocessing preset as the documents.

Usage:
    python ranked_search.py "accords gaziers avec l'Italie" --lang fr --method bm25
    python ranked_search.py "رئيس الجمهورية" --lang ar --method both
    python ranked_search.py --lang fr --preset stem        # interactive mode

From other scripts (evaluation):
    from ranked_search import Ranker
    r = Ranker(InvertedIndex.load("fr", "full"))
    r.search("query", method="bm25", k=10)   # [(doc_id, score), ...]
"""

import argparse
import heapq
import math
from collections import Counter, defaultdict

try:
    from preprocessing import PRESETS, preprocess
except ImportError:
    from preprocess import PRESETS, preprocess
from indexer import InvertedIndex


class Ranker:
    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        self.idx = index
        self.cfg = PRESETS[index.preset]
        self.k1, self.b = k1, b
        self.N = index.N
        self.avgdl = index.avgdl
        self._norms = None

    # ---------------- idf and weights ----------------
    def idf_tfidf(self, term: str) -> float:
        return math.log((1 + self.N) / (1 + self.idx.df(term))) + 1.0

    def idf_bm25(self, term: str) -> float:
        df = self.idx.df(term)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    @property
    def doc_norms(self) -> dict:
        """Euclidean norm of every TF-IDF document vector (computed once)."""
        if self._norms is None:
            sq = defaultdict(float)
            for term, plist in self.idx.postings.items():
                idf = self.idf_tfidf(term)
                for doc, tf in plist.items():
                    w = (1 + math.log(tf)) * idf
                    sq[doc] += w * w
            self._norms = {d: math.sqrt(v) for d, v in sq.items()}
        return self._norms

    def query_terms(self, query: str) -> Counter:
        return Counter(preprocess(query, self.idx.lang, self.cfg))

    # ---------------- scoring ----------------
    def score_tfidf(self, query: str) -> dict:
        q = self.query_terms(query)
        qw = {t: (1 + math.log(c)) * self.idf_tfidf(t)
              for t, c in q.items() if t in self.idx.postings}
        qnorm = math.sqrt(sum(w * w for w in qw.values()))
        if qnorm == 0:
            return {}
        dot = defaultdict(float)
        for t, wq in qw.items():
            idf = self.idf_tfidf(t)
            for doc, tf in self.idx.postings[t].items():
                dot[doc] += wq * (1 + math.log(tf)) * idf
        norms = self.doc_norms
        return {d: s / (qnorm * norms[d]) for d, s in dot.items() if norms[d] > 0}

    def score_bm25(self, query: str) -> dict:
        scores = defaultdict(float)
        for t in self.query_terms(query):
            plist = self.idx.postings.get(t)
            if not plist:
                continue
            idf = self.idf_bm25(t)
            for doc, tf in plist.items():
                dl = self.idx.doc_len[doc]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[doc] += idf * tf * (self.k1 + 1) / denom
        return dict(scores)

    def search(self, query: str, method: str = "bm25", k: int = 10) -> list:
        """Top-k [(doc_id, score)], best first. Ties broken by doc_id."""
        scores = self.score_bm25(query) if method == "bm25" else self.score_tfidf(query)
        return heapq.nsmallest(k, scores.items(), key=lambda x: (-x[1], x[0]))


# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------
def show(index: InvertedIndex, results: list, label: str):
    print(f"\n=== {label}: {len(results)} result(s) shown ===")
    for rank, (d, score) in enumerate(results, 1):
        m = index.docs[d]
        print(f"\n{rank}. [{score:.4f}] {m['title']}")
        print(f"   {m['source']} | {m['date']} | {m['category']}")
        print(f"   {m['snippet'][:200]}...")
        print(f"   {m['url']}")


def run(ranker: Ranker, query: str, method: str, top: int):
    if not ranker.query_terms(query):
        print("No usable terms in the query (only stop-words?).")
        return
    methods = ["tfidf", "bm25"] if method == "both" else [method]
    for m in methods:
        show(ranker.idx, ranker.search(query, m, top),
             "TF-IDF + cosine" if m == "tfidf" else "BM25")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--lang", default="fr", choices=["fr", "ar"])
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--method", default="bm25", choices=["tfidf", "bm25", "both"])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()

    ranker = Ranker(InvertedIndex.load(args.lang, args.preset), args.k1, args.b)
    if args.query:
        queries = [args.query]
    else:
        queries = iter(lambda: input("\nquery> ").strip(), "quit")
    for q in queries:
        if q:
            run(ranker, q, args.method, args.top)
