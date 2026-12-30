"""
Step 3 - Inverted Index
------------------------
Builds one inverted index per (language, preprocessing preset) so the same
search code can be run over every configuration of your experiment.

Index structure (all you need for Boolean, TF-IDF and BM25):
    postings : term -> {doc_id: term_frequency}
    doc_len  : doc_id -> number of indexed terms
    docs     : doc_id -> metadata (title, source, date, category, url, snippet)

Usage:
    python indexer.py --build                       # all languages x all presets
    python indexer.py --build --langs fr --presets raw full
    python indexer.py --info fr full                # statistics of one index

From other scripts:
    from indexer import InvertedIndex
    idx = InvertedIndex.load("fr", "full")
"""

import argparse
import pickle
import re
import time
from collections import Counter
from pathlib import Path

try:
    from preprocessing import PRESETS, doc_text, load_articles, preprocess
except ImportError:  # in case the file was named preprocess.py
    from preprocess import PRESETS, doc_text, load_articles, preprocess

INDEX_DIR = Path("index")


class InvertedIndex:
    def __init__(self, lang: str, preset: str):
        self.lang = lang
        self.preset = preset
        self.postings = {}   # term -> {doc_id: tf}
        self.doc_len = {}    # doc_id -> length in indexed terms
        self.docs = {}       # doc_id -> metadata

    # ---------------- properties ----------------
    @property
    def N(self) -> int:
        return len(self.doc_len)

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len.values()) / max(self.N, 1)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    # ---------------- building ----------------
    def add(self, article: dict, tokens: list):
        doc_id = article["id"]
        for term, tf in Counter(tokens).items():
            self.postings.setdefault(term, {})[doc_id] = tf
        self.doc_len[doc_id] = len(tokens)
        content = re.sub(r"\s+", " ", article.get("content", "")).strip()
        self.docs[doc_id] = {
            "id": doc_id,
            "title": article.get("title", ""),
            "source": article.get("source", ""),
            "date": article.get("date", ""),
            "category": article.get("category", ""),
            "url": article.get("url", ""),
            "snippet": content[:300],
        }

    @classmethod
    def build(cls, lang: str, preset: str, data_path=None):
        cfg = PRESETS[preset]
        idx = cls(lang, preset)
        articles = load_articles(data_path, lang) if data_path else load_articles(lang=lang)
        for a in articles:
            idx.add(a, preprocess(doc_text(a), lang, cfg))
        return idx

    # ---------------- persistence ----------------
    @staticmethod
    def path(lang: str, preset: str) -> Path:
        return INDEX_DIR / f"{lang}_{preset}.pkl"

    def save(self) -> Path:
        INDEX_DIR.mkdir(exist_ok=True)
        p = self.path(self.lang, self.preset)
        with open(p, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @classmethod
    def load(cls, lang: str, preset: str):
        p = cls.path(lang, preset)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run: python indexer.py --build")
        with open(p, "rb") as f:
            return pickle.load(f)

    # ---------------- info ----------------
    def info(self) -> str:
        n_post = sum(len(p) for p in self.postings.values())
        top = sorted(self.postings, key=self.df, reverse=True)[:10]
        return (
            f"index {self.lang}/{self.preset}: {self.N} docs, "
            f"{len(self.postings)} terms, {n_post} postings, "
            f"avg doc length {self.avgdl:.1f}\n"
            f"  most frequent terms (by df): "
            + ", ".join(f"{t}({self.df(t)})" for t in top)
        )


def build_all(langs, presets):
    print(f"{'index':14s} {'docs':>6s} {'terms':>8s} {'postings':>10s} {'MB':>6s} {'sec':>6s}")
    for lang in langs:
        for preset in presets:
            cfg = PRESETS[preset]
            if cfg.lemmatize and lang != "fr":
                continue
            t0 = time.time()
            try:
                idx = InvertedIndex.build(lang, preset)
            except RuntimeError as e:
                print(f"{lang}_{preset:9s} skipped: {e}")
                continue
            p = idx.save()
            n_post = sum(len(x) for x in idx.postings.values())
            print(f"{lang + '_' + preset:14s} {idx.N:6d} {len(idx.postings):8d} "
                  f"{n_post:10d} {p.stat().st_size / 1e6:6.1f} {time.time() - t0:6.1f}")


if __name__ == "__main__":
    # Store an importable class name in indexes built by the CLI.
    from indexer import InvertedIndex, build_all
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--langs", nargs="+", default=["fr", "ar"])
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--info", nargs=2, metavar=("LANG", "PRESET"))
    args = ap.parse_args()
    if args.build:
        build_all(args.langs, args.presets)
    elif args.info:
        print(InvertedIndex.load(*args.info).info())
    else:
        ap.print_help()
