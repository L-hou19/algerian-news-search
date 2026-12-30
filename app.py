"""Small web interface for the Algerian news search indexes."""
from functools import lru_cache
from time import perf_counter

from flask import Flask, render_template, request

from boolean_search import boolean_search
from indexer import InvertedIndex
from preprocess import PRESETS
from ranked_search import Ranker

app = Flask(__name__)
METHODS = ("bm25", "tfidf", "boolean")
LANGUAGES = ("fr", "ar")
MAX_QUERY_LENGTH = 300


@lru_cache(maxsize=12)
def load_index(lang: str, preset: str) -> InvertedIndex:
    return InvertedIndex.load(lang, preset)


def available_presets(lang: str) -> list[str]:
    return [
        name for name, cfg in PRESETS.items()
        if (lang == "fr" or not cfg.lemmatize)
        and InvertedIndex.path(lang, name).exists()
    ]


def make_result(index: InvertedIndex, doc_id: str, score=None) -> dict:
    meta = index.docs[doc_id]
    return {
        "title": meta.get("title", "Untitled article"),
        "source": meta.get("source", ""),
        "date": meta.get("date", ""),
        "category": meta.get("category", ""),
        "excerpt": meta.get("snippet", ""),
        "url": meta.get("url", ""),
        "score": score,
    }


@app.get("/")
def home():
    query = request.args.get("q", "").strip()
    lang = request.args.get("lang", "fr")
    if lang not in LANGUAGES:
        lang = "fr"
    presets = available_presets(lang)
    default_preset = "full" if "full" in presets else (presets[0] if presets else "full")
    preset = request.args.get("preset", default_preset)
    if preset not in presets:
        preset = default_preset
    method = request.args.get("method", "bm25")
    if method not in METHODS:
        method = "bm25"
    try:
        limit = max(1, min(50, int(request.args.get("limit", "10"))))
    except ValueError:
        limit = 10

    results, error, elapsed_ms = [], "", None
    if query and len(query) > MAX_QUERY_LENGTH:
        error = f"Keep the query under {MAX_QUERY_LENGTH} characters."
    elif query:
        try:
            index = load_index(lang, preset)
            started = perf_counter()
            if method == "boolean":
                doc_ids = boolean_search(index, query)[:limit]
                results = [make_result(index, doc_id) for doc_id in doc_ids]
            else:
                ranker = Ranker(index)
                ranked = ranker.search(query, method, limit)
                results = [make_result(index, doc_id, score) for doc_id, score in ranked]
            elapsed_ms = (perf_counter() - started) * 1000
            if not results:
                error = "No matching articles. Try different terms or another preprocessing preset."
        except ValueError as exc:
            error = f"Boolean query error: {exc}"
        except FileNotFoundError:
            error = f"The {lang}/{preset} index is missing. Build it with indexer.py before starting the app."
        except RuntimeError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        query=query,
        lang=lang,
        preset=preset,
        presets=presets,
        method=method,
        limit=limit,
        results=results,
        error=error,
        elapsed_ms=elapsed_ms,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
