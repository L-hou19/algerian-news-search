"""
Step 1b - Clean the collected articles (run AFTER collection, BEFORE indexing)
-------------------------------------------------------------------------------
Removes from article text:
  1. Boilerplate lines matched by rules   ("À LIRE AUSSI", app promos, social embeds...)
  2. Lines repeated in many documents      (bylines like "APS", sponsored paragraphs...)
  3. HTML leftovers                        ("div>", stray tags)
Then drops articles that became too short, and exact/near duplicates
(same first 400 letters of body text, e.g. an APS dispatch republished).

Safe to re-run: the original file is saved once as data/articles_raw.jsonl and
every run starts from that backup, so you can tune the rules and run again.

Usage:
    python clean_data.py --dry-run                 # report only, writes nothing
    python clean_data.py                           # clean and overwrite data/articles.jsonl
    python clean_data.py --min-repeat 8            # stricter: lines repeated in >=8 docs
    python clean_data.py --keep-duplicates

IMPORTANT: if you run collect_news again later, run this script again afterwards,
then rebuild the indexes (python indexer.py --build).
"""

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path

DATA = Path("data/articles.jsonl")
RAW = Path("data/articles_raw.jsonl")
CSV = Path("data/articles.csv")
MIN_WORDS = 50
MAX_AUTO_LINE_LEN = 400  # only short/medium lines can be auto-removed as repeated

# Each rule = (name, regex). A line matching any rule is deleted.
# Add your own rules here after looking at the report.
SKIP = r"[^\w\n]*"   # optional emoji / bullet / punctuation before the text
RULES = [
    ("read-also", re.compile(
        rf"^{SKIP}(?:[àa]\s+lire\s+(?:aussi|également|egalement)|lire\s+(?:aussi|également|la\s+suite|plus)"
        rf"|sur\s+le\s+m[êe]me\s+sujet|[àa]\s+ne\s+pas\s+rater|voir\s+aussi|[àa]\s+d[ée]couvrir)\b",
        re.I)),
    ("social/share", re.compile(
        rf"^{SKIP}(?:voir\s+cette\s+publication\s+sur|suivez[\s-]+nous|abonnez[\s-]+vous"
        rf"|partager\s+(?:sur|cet)|newsletter|rejoignez[\s-]+nous)\b", re.I)),
    ("ar-app-promo", re.compile(r"تطبيق\s+النهار|اضغط\s+على\s+الصورة|إضغط\s+على\s+الصورة")),
    ("ar-read-also", re.compile(
        rf"^{SKIP}(?:اقرأ|إقرأ|قراءة)\s+(?:أيضا|أيضاً|ايضا|المزيد)|^{SKIP}تابعونا")),
    ("html-leftover", re.compile(
        r"^\s*(?:</?\s*(?:div|span|p|br|img|a|iframe|script|figure|ul|li)\b[^>]*>?"
        r"|(?:div|span|p|br|iframe|script|figure|ul|li)\s*>)\s*$", re.I)),
]
# EASY WAY TO ADD YOUR OWN RULES (plain text, no regex, case-insensitive).
# Copy the beginning of the unwanted line exactly as it appears in the data.
BLOCK_PREFIXES = [          # a line that STARTS with one of these is deleted
    "Kaspersky est une société internationale",
    "À propos de Kaspersky",
    "A propos de Kaspersky",
]
BLOCK_CONTAINS = [          # a line that CONTAINS one of these is deleted
]

TAG = re.compile(r"<[^>]{1,200}>")   # inline tags like <br>, <a href=...>


def line_rule(line: str):
    low = line.lower()
    if any(low.startswith(p.lower()) for p in BLOCK_PREFIXES):
        return "block-prefix"
    if any(c.lower() in low for c in BLOCK_CONTAINS):
        return "block-contains"
    for name, rx in RULES:
        if rx.search(line):
            return name
    return None


def norm_key(text: str) -> str:
    """Letters/digits only, lowercase: used for duplicate detection."""
    return re.sub(r"[\W_]+", "", text.lower())


def load(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def clean_all(articles, min_repeat, keep_duplicates):
    report = Counter()
    # --- pass 1: rule-based removal + strip tags
    stage1 = []
    for a in articles:
        kept = []
        for raw_line in a["content"].split("\n"):
            line = TAG.sub("", raw_line).strip()
            if not line:
                continue
            rule = line_rule(line)
            if rule:
                report[f"rule:{rule}"] += 1
                continue
            kept.append(line)
        stage1.append((a, kept))

    # --- pass 2: lines repeated across many different documents
    line_docs = Counter()
    for _, lines in stage1:
        for line in set(lines):
            if len(line) <= MAX_AUTO_LINE_LEN:
                line_docs[line] += 1
    auto = {l for l, n in line_docs.items() if n >= min_repeat}

    cleaned = []
    for a, lines in stage1:
        out = []
        for line in lines:
            if line in auto:
                report["auto:repeated-line"] += 1
                continue
            out.append(line)
        b = dict(a)
        b["content"] = "\n".join(out)
        cleaned.append(b)

    # --- pass 3: too short
    before = len(cleaned)
    cleaned = [a for a in cleaned if len(a["content"].split()) >= MIN_WORDS]
    report["dropped:too-short"] = before - len(cleaned)

    # --- pass 4: duplicates
    if not keep_duplicates:
        seen, unique = set(), []
        for a in cleaned:
            key = (a.get("language"), norm_key(a["content"])[:400])
            if key in seen:
                report["dropped:duplicate"] += 1
                continue
            seen.add(key)
            unique.append(a)
        cleaned = unique

    return cleaned, report, line_docs, auto


def write(articles):
    with open(DATA, "w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    cols = ["id", "title", "content", "date", "category", "tags", "source", "language", "url"]
    with open(CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for a in articles:
            row = dict(a)
            if isinstance(row.get("tags"), list):
                row["tags"] = "; ".join(row["tags"])
            w.writerow(row)


def avg_words(arts):
    return sum(len(a["content"].split()) for a in arts) / max(len(arts), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-repeat", type=int, default=5,
                    help="remove lines that appear in >= N different articles (default 5)")
    ap.add_argument("--keep-duplicates", action="store_true")
    args = ap.parse_args()

    if not RAW.exists():
        if not DATA.exists():
            raise SystemExit(f"{DATA} not found. Run collect_news first.")
        if not args.dry_run:
            shutil.copy(DATA, RAW)
            print(f"Backup of original data saved to {RAW}")
    source = RAW if RAW.exists() else DATA
    articles = load(source)

    cleaned, report, line_docs, auto = clean_all(articles, args.min_repeat, args.keep_duplicates)

    print(f"\nInput : {len(articles)} articles, avg {avg_words(articles):.0f} words")
    print(f"Output: {len(cleaned)} articles, avg {avg_words(cleaned):.0f} words\n")
    print("Removed:")
    for k, v in sorted(report.items()):
        print(f"  {k:28s} {v}")
    print(f"\nLines auto-removed because they repeat in >= {args.min_repeat} articles "
          f"(REVIEW THIS LIST):")
    for line in sorted(auto, key=lambda l: -line_docs[l])[:40]:
        print(f"  {line_docs[line]:4d} | {line[:90]}")
    langs = Counter(a["language"] for a in cleaned)
    print("\nBy language:", dict(langs))

    if args.dry_run:
        print("\n(dry run: nothing written)")
    else:
        write(cleaned)
        print(f"\nWrote {DATA} and {CSV}. Now rebuild: python indexer.py --build")


if __name__ == "__main__":
    main()
