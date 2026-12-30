"""
Step 4a - Boolean Retrieval (AND / OR / NOT)
---------------------------------------------
Query syntax:
    président AND Niger
    (gaz OR pétrole) AND NOT football
    ministre Niger              <- adjacent terms mean AND (implicit)

Rules:
    * Operators must be UPPERCASE: AND, OR, NOT  (so French "et"/"ou" stay normal words)
    * Precedence: NOT > AND > OR; use parentheses to change it
    * Every term goes through the SAME preprocessing as the documents
      (accents, stemming...). A word that becomes several tokens is AND-ed.
    * A word removed by preprocessing (a stop-word) is ignored
    * Boolean retrieval has no relevance score: results are sorted by date (newest first)

Usage:
    python boolean_search.py "président AND (Niger OR Mali)" --lang fr --preset full
    python boolean_search.py --lang ar --preset full        # interactive mode
"""

import argparse
import re

try:
    from preprocessing import PRESETS, preprocess
except ImportError:
    from preprocess import PRESETS, preprocess
from indexer import InvertedIndex

OPERATORS = {"AND", "OR", "NOT"}


# None means "neutral" (a stop-word-only term): ignored in AND / OR.
def _and(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a & b


def _or(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a | b


class _Parser:
    def __init__(self, tokens, index: InvertedIndex):
        self.t = tokens
        self.i = 0
        self.idx = index
        self.cfg = PRESETS[index.preset]
        self.universe = set(index.docs)

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse(self):
        result = self.or_expr()
        if self.peek() is not None:
            raise ValueError(f"Unexpected '{self.peek()}'")
        return result

    def or_expr(self):
        left = self.and_expr()
        while self.peek() == "OR":
            self.eat()
            left = _or(left, self.and_expr())
        return left

    def and_expr(self):
        left = self.not_expr()
        while True:
            p = self.peek()
            if p == "AND":
                self.eat()
                left = _and(left, self.not_expr())
            elif p is not None and p not in ("OR", ")"):   # implicit AND
                left = _and(left, self.not_expr())
            else:
                return left

    def not_expr(self):
        if self.peek() == "NOT":
            self.eat()
            inner = self.not_expr()
            return None if inner is None else self.universe - inner
        return self.atom()

    def atom(self):
        tok = self.eat()
        if tok is None:
            raise ValueError("Query ended unexpectedly (missing term after operator?)")
        if tok == "(":
            result = self.or_expr()
            if self.eat() != ")":
                raise ValueError("Missing closing parenthesis")
            return result
        if tok in OPERATORS or tok == ")":
            raise ValueError(f"Unexpected '{tok}'")
        return self.term(tok)

    def term(self, word):
        terms = preprocess(word, self.idx.lang, self.cfg)
        if not terms:
            return None
        result = None
        for t in terms:
            docs = set(self.idx.postings.get(t, ()))
            result = docs if result is None else result & docs
        return result


def boolean_search(index: InvertedIndex, query: str) -> list:
    """Return the list of matching doc_ids, newest first."""
    tokens = re.findall(r"\(|\)|[^\s()]+", query)
    if not tokens:
        return []
    result = _Parser(tokens, index).parse()
    if result is None:
        return []
    return sorted(result, key=lambda d: (index.docs[d]["date"], d), reverse=True)


def show(index: InvertedIndex, doc_ids: list, top: int = 10):
    print(f"\n{len(doc_ids)} result(s)")
    for rank, d in enumerate(doc_ids[:top], 1):
        m = index.docs[d]
        print(f"\n{rank}. {m['title']}")
        print(f"   {m['source']} | {m['date']} | {m['category']}")
        print(f"   {m['snippet'][:200]}...")
        print(f"   {m['url']}")
    if len(doc_ids) > top:
        print(f"\n... {len(doc_ids) - top} more (use --top N)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--lang", default="fr", choices=["fr", "ar"])
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    idx = InvertedIndex.load(args.lang, args.preset)
    if args.query:
        queries = [args.query]
    else:
        queries = iter(lambda: input("\nquery> ").strip(), "quit")

    for q in queries:
        if not q:
            continue
        try:
            show(idx, boolean_search(idx, q), args.top)
        except ValueError as e:
            print("Query error:", e)
