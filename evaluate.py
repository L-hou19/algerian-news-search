"""
Step 5 - Evaluation (pooling + Precision / Recall / F1 / MAP + latency)
------------------------------------------------------------------------
Workflow
    1. python evaluate.py template              -> writes queries.json (starter queries, EDIT THEM)
    2. python evaluate.py pool                  -> writes eval/judgments_fr.csv and _ar.csv
    3. YOU open those CSV files (Excel / LibreOffice) and fill the column
       "relevant" with 1 (relevant) or 0 (not relevant) for every row. Save as CSV.
    4. python evaluate.py score                 -> results tables + eval/results_*.csv

How pooling works
    Every configuration (each preprocessing preset x each method: BM25, TF-IDF,
    and Boolean when the query has a "boolean" expression) returns its top-N
    documents. The UNION of all those lists is the pool you judge. Documents that
    nobody retrieved are assumed not relevant, so Recall is relative to the pool
    (standard IR practice; mention it in your report).

Metrics (macro-averaged over queries that have >= 1 relevant document)
    P@K   precision of the top K            (divides by K even if fewer are returned)
    R@K   recall of the top K relative to the judged relevant set
    F1@K  harmonic mean of P@K and R@K
    MAP   mean average precision over the top N (N = --depth), rank-aware
    ms/q  average query latency          terms = vocabulary size of the index
Boolean retrieval has no relevance score: its list is ordered newest first.

queries.json format:
    {"fr": [{"id": "fr01", "text": "free-text query", "boolean": "A AND (B OR C)",
             "type": "entity"}, ...],
     "ar": [...]}
"boolean" and "type" are optional.
"""

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

try:
    from preprocessing import PRESETS, load_articles
except ImportError:
    from preprocess import PRESETS, load_articles
from boolean_search import boolean_search
from indexer import InvertedIndex
from ranked_search import Ranker

EVAL_DIR = Path("eval")
METHODS = ["bm25", "tfidf", "boolean"]

# Starter queries based on topics seen in the collected data. EDIT THEM:
# every query needs several relevant articles in YOUR corpus (the pool will show it).
STARTER = {
    "fr": [
        {"id": "fr01", "text": "Sonatrach gaz", "boolean": "Sonatrach AND gaz", "type": "entity"},
        {"id": "fr02", "text": "Sahara occidental Polisario", "boolean": "Sahara AND Polisario", "type": "medium"},
        {"id": "fr03", "text": "équipe nationale football qualification",
         "boolean": "(football OR sélection) AND (qualification OR éliminatoires)", "type": "medium"},
        {"id": "fr04", "text": "Air Algérie billets", "boolean": "Air AND billets", "type": "short"},
        {"id": "fr05", "text": "pension retraités France Algérie",
         "boolean": "(pension OR retraités) AND France", "type": "medium"},
        {"id": "fr06", "text": "cybersécurité protection des données",
         "boolean": "cybersécurité AND données", "type": "medium"},
        {"id": "fr07", "text": "déploiement de l'armée algérienne au Niger",
         "boolean": "Niger AND (armée OR ANP)", "type": "long"},
        {"id": "fr08", "text": "festival cinéma culture", "boolean": "festival AND (cinéma OR film)", "type": "medium"},
        {"id": "fr09", "text": "prix du pétrole", "boolean": "pétrole AND prix", "type": "short"},
        {"id": "fr10", "text": "tunnels Kherrata Béjaïa", "boolean": "tunnels AND Kherrata", "type": "entity"},
    ],
    "ar": [
        {"id": "ar01", "text": "الكاف كأس أمم أفريقيا", "boolean": "الكاف AND كأس", "type": "medium"},
        {"id": "ar02", "text": "الجيش الوطني الشعبي", "boolean": "الجيش AND الشعبي", "type": "medium"},
        {"id": "ar03", "text": "عطاف التعاون الثنائي", "boolean": "عطاف AND التعاون", "type": "medium"},
        {"id": "ar04", "text": "المخدرات", "boolean": "المخدرات", "type": "short"},
        {"id": "ar05", "text": "الوزير الأول الرئيس العراقي", "boolean": "الوزير AND العراقي", "type": "long"},
        {"id": "ar06", "text": "الصحراء الغربية البوليساريو", "boolean": "الصحراء AND البوليساريو", "type": "medium"},
        {"id": "ar07", "text": "أسعار النفط", "boolean": "النفط AND أسعار", "type": "short"},
        {"id": "ar08", "text": "المنتخب الوطني مباراة", "boolean": "المنتخب AND مباراة", "type": "medium"},
        {"id": "ar09", "text": "وزارة التربية الامتحانات", "boolean": "التربية AND الامتحانات", "type": "medium"},
        {"id": "ar10", "text": "تبون يستقبل سفير", "boolean": "تبون AND سفير", "type": "medium"},
    ],
}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load_queries(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for lang, qs in data.items():
        for q in qs:
            if "id" not in q or "text" not in q:
                raise SystemExit(f"{path}: every query needs 'id' and 'text' ({lang})")
    return data


def available_presets(lang: str, wanted=None) -> list:
    names = wanted or list(PRESETS)
    return [p for p in names if p in PRESETS and InvertedIndex.path(lang, p).exists()]


def retrieve(idx, ranker, q: dict, method: str, depth: int):
    """Ordered list of doc_ids (or None if the method does not apply)."""
    if method == "boolean":
        expr = q.get("boolean")
        if not expr:
            return None
        try:
            return boolean_search(idx, expr)[:depth]
        except ValueError as e:
            print(f"  [warn] bad Boolean query {q['id']} ({expr!r}): {e}")
            return None
    return [d for d, _ in ranker.search(q["text"], method, depth)]


def dict_reader(f):
    """DictReader that auto-detects , ; or TAB (Excel/LibreOffice with a French or
    Algerian locale saves CSV files with semicolons)."""
    header = f.readline()
    f.seek(0)
    delim = max([",", ";", "\t"], key=header.count)
    return csv.DictReader(f, delimiter=delim)


def read_judgments_raw(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(r["query_id"], r["doc_id"]): (r.get("relevant") or "").strip()
                for r in dict_reader(f)}


def parse_flag(v: str):
    v = (v or "").strip().lower()
    if v in ("1", "y", "yes", "true", "relevant", "r"):
        return True
    if v in ("0", "n", "no", "false", "non"):
        return False
    return None  # blank / unknown = not judged


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def prf(ranked: list, rel: set, k: int):
    hits = sum(1 for d in ranked[:k] if d in rel)
    p = hits / k
    r = hits / len(rel)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def average_precision(ranked: list, rel: set) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------
def cmd_template(a):
    if Path(a.queries).exists() and not a.force:
        raise SystemExit(f"{a.queries} already exists (use --force to overwrite)")
    with open(a.queries, "w", encoding="utf-8") as f:
        json.dump(STARTER, f, ensure_ascii=False, indent=2)
    print(f"Wrote {a.queries}. Edit the queries, then run: python evaluate.py pool")


def cmd_pool(a):
    queries = load_queries(a.queries)
    EVAL_DIR.mkdir(exist_ok=True)
    for lang, qs in queries.items():
        if lang not in a.langs:
            continue
        presets = available_presets(lang, a.pool_presets)
        if not presets:
            print(f"[{lang}] no indexes found. Run: python indexer.py --build")
            continue
        pool, meta = defaultdict(set), {}
        for preset in presets:
            idx = InvertedIndex.load(lang, preset)
            meta = idx.docs
            ranker = Ranker(idx)
            for q in qs:
                for m in METHODS:
                    docs = retrieve(idx, ranker, q, m, a.depth)
                    if docs:
                        pool[q["id"]].update(docs)

        previews = {}
        try:
            for art in load_articles(lang=lang):
                previews[art["id"]] = re.sub(r"\s+", " ", art.get("content", ""))[:500]
        except FileNotFoundError:
            pass

        path = EVAL_DIR / f"judgments_{lang}.csv"
        old = read_judgments_raw(path)
        rows, kept = [], 0
        for q in qs:
            for d in sorted(pool[q["id"]], key=lambda d: meta[d]["title"]):
                m = meta[d]
                prev = old.get((q["id"], d), "")
                kept += bool(prev)
                rows.append({
                    "query_id": q["id"], "query": q["text"], "doc_id": d, "relevant": prev,
                    "title": m["title"], "source": m["source"], "date": m["date"],
                    "preview": previews.get(d, m["snippet"]), "url": m["url"],
                })
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["query_id"])
            w.writeheader()
            w.writerows(rows)
        print(f"\n[{lang}] {len(rows)} documents to judge -> {path} "
              f"({kept} judgments kept from the previous file)")
        for q in qs:
            print(f"   {q['id']}: {len(pool[q['id']]):3d} docs   {q['text']}")


def load_qrels(path: Path):
    rel, judged, unjudged = defaultdict(set), defaultdict(int), 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in dict_reader(f):
            flag = parse_flag(r.get("relevant"))
            if flag is None:
                unjudged += 1
                continue
            judged[r["query_id"]] += 1
            if flag:
                rel[r["query_id"]].add(r["doc_id"])
    return rel, judged, unjudged


def cmd_score(a):
    queries = load_queries(a.queries)
    method_order = {m: i for i, m in enumerate(METHODS)}
    for lang, qs in queries.items():
        if lang not in a.langs:
            continue
        jpath = EVAL_DIR / f"judgments_{lang}.csv"
        if not jpath.exists():
            print(f"[{lang}] {jpath} not found. Run: python evaluate.py pool")
            continue
        rel, judged, unjudged = load_qrels(jpath)
        usable = [q for q in qs if rel.get(q["id"])]
        skipped = [q["id"] for q in qs if not rel.get(q["id"])]
        print(f"\n{'=' * 78}\n{lang.upper()}  {len(usable)} queries with relevant documents"
              f"  (K={a.k}, depth={a.depth})")
        if unjudged:
            print(f"  [warn] {unjudged} rows have an empty 'relevant' cell: treated as NOT relevant")
        if skipped:
            print(f"  [note] skipped (no relevant docs judged): {', '.join(skipped)}")
        if not usable:
            continue

        agg, per_query = defaultdict(list), []
        for preset in available_presets(lang, a.presets):
            idx = InvertedIndex.load(lang, preset)
            ranker = Ranker(idx)
            ranker.doc_norms  # warm-up so TF-IDF latency excludes the one-off norm computation
            for m in a.methods:
                for q in usable:
                    ranked = retrieve(idx, ranker, q, m, a.depth)
                    if ranked is None:
                        continue
                    t0 = time.perf_counter()
                    for _ in range(3):
                        retrieve(idx, ranker, q, m, a.depth)
                    ms = (time.perf_counter() - t0) / 3 * 1000
                    r_set = rel[q["id"]]
                    p, r, f = prf(ranked, r_set, a.k)
                    ap = average_precision(ranked, r_set)
                    agg[(preset, m)].append((p, r, f, ap, ms, len(idx.postings)))
                    per_query.append({
                        "lang": lang, "preset": preset, "method": m, "query_id": q["id"],
                        "type": q.get("type", ""), "n_relevant": len(r_set), "returned": len(ranked),
                        f"P@{a.k}": round(p, 4), f"R@{a.k}": round(r, 4), f"F1@{a.k}": round(f, 4),
                        "AP": round(ap, 4), "ms": round(ms, 3),
                    })

        preset_order = {p: i for i, p in enumerate(PRESETS)}
        keys = sorted(agg, key=lambda k: (method_order[k[1]], preset_order[k[0]]))
        header = (f"{'method':8s} {'preset':7s} {'n':>3s} {'P@' + str(a.k):>7s} {'R@' + str(a.k):>7s} "
                  f"{'F1@' + str(a.k):>7s} {'MAP':>7s} {'ms/q':>7s} {'terms':>8s}")
        print("\n" + header + "\n" + "-" * len(header))
        summary = []
        prev_method = None
        for key in keys:
            preset, m = key
            vals = agg[key]
            n = len(vals)
            mean = [sum(v[i] for v in vals) / n for i in range(5)]
            if prev_method and prev_method != m:
                print()
            prev_method = m
            print(f"{m:8s} {preset:7s} {n:3d} {mean[0]:7.3f} {mean[1]:7.3f} {mean[2]:7.3f} "
                  f"{mean[3]:7.3f} {mean[4]:7.2f} {vals[0][5]:8d}")
            summary.append({"lang": lang, "method": m, "preset": preset, "n_queries": n,
                            f"P@{a.k}": round(mean[0], 4), f"R@{a.k}": round(mean[1], 4),
                            f"F1@{a.k}": round(mean[2], 4), "MAP": round(mean[3], 4),
                            "ms_per_query": round(mean[4], 3), "terms": vals[0][5]})

        with open(EVAL_DIR / f"results_{lang}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        with open(EVAL_DIR / f"per_query_{lang}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_query[0].keys()))
            w.writeheader()
            w.writerows(per_query)
        print(f"\nSaved eval/results_{lang}.csv and eval/per_query_{lang}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--queries", default="queries.json")
        p.add_argument("--langs", nargs="+", default=["fr", "ar"])
        p.add_argument("--depth", type=int, default=10,
                       help="how many results each configuration contributes to the pool (default 10)")

    p = sub.add_parser("template", help="write a starter queries.json")
    p.add_argument("--queries", default="queries.json")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_template)

    p = sub.add_parser("pool", help="build the judgment files")
    common(p)
    p.add_argument("--pool-presets", nargs="+", default=None,
                   help="only pool these presets (fewer judgments, slightly more bias)")
    p.set_defaults(fn=cmd_pool)

    p = sub.add_parser("score", help="compute the metrics from the judged files")
    common(p)
    p.add_argument("--k", type=int, default=10, help="cutoff for P@K, R@K, F1@K (default 10)")
    p.add_argument("--presets", nargs="+", default=None)
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.set_defaults(fn=cmd_score)

    args = ap.parse_args()
    args.fn(args)
