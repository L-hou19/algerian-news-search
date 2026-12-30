"""
Step 1 - Data Collection (v7) for the Algerian News Search Engine
------------------------------------------------------------------
Features:
  * Browser impersonation (curl_cffi) to avoid blocks
  * RSS pagination (?paged=N) to reach older articles
  * Verified category feeds (from --discover) + inferred categories
  * Per-feed cap AND per-source cap, so every topic/source gets a share
  * --discover  : list category feed URLs found on a site's homepage
  * --test      : check which feeds work
  * --recategorize : re-map categories of already collected articles

Install:
    pip install feedparser trafilatura pandas curl_cffi

Usage:
    python collect_news_v4.py --discover
    python collect_news_v4.py --test
    python collect_news_v4.py --pages 5 --max-per-feed 40 --max-per-source 250
    python collect_news_v4.py --recategorize

Output:
    data/articles.jsonl   (used by the next steps)
    data/articles.csv
"""

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.robotparser import RobotFileParser

import feedparser
import pandas as pd
import trafilatura

try:
    from curl_cffi import requests as http
    IMPERSONATE = {"impersonate": "chrome"}
    HEADERS = {"Accept-Language": "fr-FR,fr;q=0.9,ar;q=0.8,en;q=0.7"}
    print("[info] using curl_cffi (browser impersonation)")
except ImportError:
    import requests as http
    IMPERSONATE = {}
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "fr-FR,fr;q=0.9,ar;q=0.8,en;q=0.7",
    }
    print("[info] curl_cffi not installed -> using plain requests")

# ----------------------------------------------------------------------
# SOURCES: (source name, language, category, RSS url)
#   category in {politics, economy, sports, technology, culture, society}
#       -> label is trusted as is
#   category == "general" -> inferred from RSS tags / URL
# ----------------------------------------------------------------------
FEEDS = [
    # --- TSA (fr)
    ("TSA Algerie", "fr", "politics",   "https://www.tsa-algerie.com/category/politique/feed/"),
    ("TSA Algerie", "fr", "economy",    "https://www.tsa-algerie.com/category/economie/feed/"),
    ("TSA Algerie", "fr", "sports",     "https://www.tsa-algerie.com/category/sport/feed/"),
    ("TSA Algerie", "fr", "society",    "https://www.tsa-algerie.com/category/societe/feed/"),
    ("TSA Algerie", "fr", "society",    "https://www.tsa-algerie.com/category/divers/feed/"),
    ("TSA Algerie", "fr", "general",    "https://www.tsa-algerie.com/category/actualite/feed/"),
    ("TSA Algerie", "fr", "general",    "https://www.tsa-algerie.com/feed/"),
    # --- Algerie360 (fr)
    ("Algerie360", "fr", "politics",    "https://www.algerie360.com/category/politique/feed/"),
    ("Algerie360", "fr", "economy",     "https://www.algerie360.com/category/economie/feed/"),
    ("Algerie360", "fr", "economy",     "https://www.algerie360.com/category/immobilier/feed/"),
    ("Algerie360", "fr", "sports",      "https://www.algerie360.com/category/sport/feed/"),
    ("Algerie360", "fr", "technology",  "https://www.algerie360.com/category/high-tech/feed/"),
    ("Algerie360", "fr", "technology",  "https://www.algerie360.com/category/automobile/feed/"),
    ("Algerie360", "fr", "society",     "https://www.algerie360.com/category/societe/feed/"),
    ("Algerie360", "fr", "society",     "https://www.algerie360.com/category/femme-sante/feed/"),
    ("Algerie360", "fr", "culture",     "https://www.algerie360.com/category/divertissement/feed/"),
    ("Algerie360", "fr", "culture",     "https://www.algerie360.com/category/tourisme-en-algerie/feed/"),
    ("Algerie360", "fr", "general",     "https://www.algerie360.com/category/algerie/feed/"),
    ("Algerie360", "fr", "general",     "https://www.algerie360.com/feed/"),
    # --- Le Matin d'Algerie (fr)
    ("Le Matin d'Algerie", "fr", "politics", "https://lematindalgerie.com/category/politique/feed/"),
    ("Le Matin d'Algerie", "fr", "general",  "https://lematindalgerie.com/feed/"),
    # --- Algerie Eco (fr)
    ("Algerie Eco", "fr", "economy",    "https://www.algerie-eco.com/category/finance/feed/"),
    ("Algerie Eco", "fr", "economy",    "https://www.algerie-eco.com/category/energie/feed/"),
    ("Algerie Eco", "fr", "economy",    "https://www.algerie-eco.com/category/industrie/feed/"),
    ("Algerie Eco", "fr", "economy",    "https://www.algerie-eco.com/category/agriculture/feed/"),
    ("Algerie Eco", "fr", "technology", "https://www.algerie-eco.com/category/tic/feed/"),
    ("Algerie Eco", "fr", "general",    "https://www.algerie-eco.com/category/actualite/feed/"),
    # --- DzFoot (fr)
    ("DzFoot", "fr", "sports",          "https://www.dzfoot.com/feed/"),
    # --- Arabic
    ("Echorouk",  "ar", "general",      "https://www.echoroukonline.com/feed"),
    ("Ennahar",   "ar", "general",      "https://www.ennaharonline.com/feed/"),
    ("El Khabar", "ar", "general",      "https://www.elkhabar.com/feed"),
]

# Explicit-category feeds first, so an article that appears in both a
# category feed and a general feed keeps the reliable label. (stable sort)
FEEDS.sort(key=lambda f: f[2] == "general")

# Custom caps per source (otherwise --max-per-source applies)
SOURCE_CAPS = {"DzFoot": 60, "Echorouk": 300, "Ennahar": 300, "El Khabar": 300}

# Per-source overrides of (pages, max_per_feed). Arabic sources only have
# general feeds, so they need many pages to reach a decent corpus size.
# RSS pages hold ~10 items, so 30 pages ~ 300 items.
FEED_LIMITS = {
    "Echorouk":  (30, 300),
    "Ennahar":   (30, 300),
    "El Khabar": (30, 300),
}

# Sites to scan with --discover (add more; look for culture / society)
DISCOVER_SITES = [
    "https://www.tsa-algerie.com",
    "https://www.algerie360.com",
    "https://lematindalgerie.com",
    "https://www.algerie-eco.com",
    "https://www.echoroukonline.com",
    "https://www.ennaharonline.com",
    "https://www.elkhabar.com",
    "https://www.lesoirdalgerie.com",
    "https://www.elmoudjahid.dz",
    "https://www.algerie-focus.com",
    "https://www.observalgerie.com",
    "https://www.dzairdaily.com",
]

# ----------------------------------------------------------------------
# Category mapping (French + Arabic keywords)
# ----------------------------------------------------------------------
CATEGORY_KEYWORDS = {
    "politics": ["politique", "politics", "gouvernement", "presidence", "presidentielle",
                 "president", "parlement", "assemblee", "senat", "diplomatie",
                 "diplomatique", "ambassade", "ambassadeur", "ministre", "ministere",
                 "elections", "anp", "armee", "polisario", "sahara", "international",
                 "monde", "maghreb", "relations",
                 "سياسة", "سياسي", "الحكومة", "البرلمان", "رئاسة", "وطني",
                 "العالم", "الجيش", "الدفاع", "وزارة", "الوزير", "الخارجية",
                 "الدبلوماسية", "سفير", "الرئيس"],
    "economy": ["economie", "economy", "finance", "finances", "business", "energie",
                "banque", "commerce", "industrie", "agriculture", "immobilier",
                "entreprises", "gaz", "petrole",
                "اقتصاد", "مال", "أعمال", "بنوك", "طاقة", "تجارة", "فلاحة"],
    "sports": ["sport", "sports", "football", "foot", "mercato", "handball",
               "basket", "can", "mondial", "رياضة", "رياضي", "كرة", "كأس"],
    "technology": ["tech", "technologie", "technologies", "numerique", "digital",
                   "internet", "innovation", "startup", "tic", "intelligence",
                   "تكنولوجيا", "تقنية", "رقمنة", "علوم", "إنترنت"],
    "culture": ["culture", "cinema", "musique", "livre", "livres", "arts", "theatre",
                "patrimoine", "poesie", "poete", "recueil", "roman", "ecrivain",
                "litterature", "exposition", "festival", "chanteur",
                "ثقافة", "فن", "سينما", "كتاب", "مسرح", "مهرجان", "شعر",
                "رواية", "أدب", "معرض", "موسيقى"],
    "society": ["societe", "sante", "education", "justice", "divers", "environnement",
                "meteo", "retraite", "retraites", "pension", "pensions", "drogue",
                "drogues", "crime", "criminalite", "ordonnances", "medecins",
                "logement", "universite", "ecole",
                "مجتمع", "حوادث", "صحة", "تعليم", "قضاء", "عدالة", "بيئة",
                "المخدرات", "جريمة", "متقاعدين", "جامعة", "مدرسة"],
}


def _norm(s: str) -> str:
    """Lowercase, strip accents/Arabic diacritics, unify a few Arabic letters."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("\u0649", "\u064a").replace("\u0629", "\u0647")


def _strip_al(tok: str) -> str:
    """Remove the Arabic definite article (ال) so 'الرياضة' matches 'رياضة'."""
    return tok[2:] if tok.startswith("\u0627\u0644") and len(tok) > 4 else tok


NORM_KEYWORDS = {
    cat: {_strip_al(_norm(k)) for k in kws} for cat, kws in CATEGORY_KEYWORDS.items()
}


def _score(text: str) -> Counter:
    scores = Counter()
    for tok in re.findall(r"\w+", _norm(text)):
        tok = _strip_al(tok)
        for cat, kws in NORM_KEYWORDS.items():
            for kw in kws:
                if tok == kw or (len(kw) >= 5 and tok.startswith(kw)):
                    scores[cat] += 1
                    break  # count each token once per category
    return scores


def map_category(tags, url: str, title: str = "") -> str:
    """Infer one of the 6 topics from RSS tags + URL path; if nothing matches,
    fall back to the article title. Returns '' if still unknown."""
    primary = " ".join(tags) + " " + unquote(urlparse(url).path).replace("-", " ")
    scores = _score(primary)
    if not scores and title:
        scores = _score(title)
    return scores.most_common(1)[0][0] if scores else ""


# ----------------------------------------------------------------------
# Networking helpers
# ----------------------------------------------------------------------
OUT_DIR = Path("data")
MIN_WORDS = 50
_robots_cache = {}


def get(url: str, retries: int = 2):
    last = None
    for attempt in range(retries + 1):
        try:
            return http.get(url, headers=HEADERS, timeout=25,
                            allow_redirects=True, **IMPERSONATE)
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def allowed_by_robots(url: str) -> bool:
    parts = urlparse(url)
    base = f"{parts.scheme}://{parts.netloc}"
    if base not in _robots_cache:
        rp = RobotFileParser()
        try:
            r = get(base + "/robots.txt", retries=0)
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                rp = None
        except Exception:
            rp = None
        _robots_cache[base] = rp
    rp = _robots_cache[base]
    return True if rp is None else rp.can_fetch("*", url)


def load_feed(feed_url: str):
    """Return (entries, status_message). Never raises."""
    try:
        r = get(feed_url)
    except Exception as e:
        return [], f"network error: {type(e).__name__}"
    if r.status_code != 200:
        return [], f"HTTP {r.status_code}"
    parsed = feedparser.parse(r.content)
    if not parsed.entries:
        return [], "HTTP 200 but no entries (not an RSS feed?)"
    return parsed.entries, f"OK ({len(parsed.entries)} entries)"


def load_feed_paged(feed_url: str, pages: int, delay: float, wanted: int):
    """Load pages 1..N of a WordPress-style feed (?paged=N). Stops when a page
    is empty, repeats itself, or enough entries were gathered."""
    entries, seen, p = [], set(), 0
    for p in range(1, pages + 1):
        if p == 1:
            url = feed_url
        else:
            sep = "&" if "?" in feed_url else "?"
            url = f"{feed_url}{sep}paged={p}"
        page_entries, msg = load_feed(url)
        if not page_entries:
            if p == 1:
                return [], msg
            break
        fresh = [e for e in page_entries if e.get("link") not in seen]
        if not fresh:  # site ignores ?paged -> same page again
            break
        for e in fresh:
            seen.add(e.get("link"))
        entries.extend(fresh)
        if len(entries) >= wanted:
            break
        time.sleep(delay)
    return entries, f"OK ({len(entries)} entries over {p} page(s))"


def parse_date(entry) -> str:
    for key in ("published_parsed", "updated_parsed"):
        t = entry.get(key)
        if t:
            return datetime(*t[:6]).strftime("%Y-%m-%d")
    return ""


def fetch_text(url: str) -> str:
    r = get(url)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    text = trafilatura.extract(
        r.text, include_comments=False, include_tables=False, favor_precision=True
    )
    return (text or "").strip()


# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------
def load_existing() -> dict:
    path = OUT_DIR / "articles.jsonl"
    articles = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                art = json.loads(line)
                articles[art["url"]] = art
    return articles


def save(articles: dict):
    rows = list(articles.values())
    with open(OUT_DIR / "articles.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    if "tags" in df.columns:
        df["tags"] = df["tags"].apply(
            lambda t: "; ".join(t) if isinstance(t, list) else t
        )
    df.to_csv(OUT_DIR / "articles.csv", index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------
def discover(sites):
    """Print candidate category feed URLs found on each site's homepage."""
    for base in sites:
        try:
            r = get(base, retries=1)
            if r.status_code != 200:
                print(f"\n{base}\n   ! HTTP {r.status_code}")
                continue
            html = r.text
        except Exception as e:
            print(f"\n{base}\n   ! {type(e).__name__}")
            continue
        slugs = sorted(set(re.findall(r"/category/([^/\"'?#\s]+)/", html)))
        print(f"\n{base}")
        if not slugs:
            print("   (no /category/ links found - site may not use WordPress "
                  "categories)")
        for s in slugs:
            feed = f"{base.rstrip('/')}/category/{s}/feed/"
            label = unquote(s)
            print(f"   {feed}" + (f"    [{label}]" if label != s else ""))
        time.sleep(1)


def test_feeds():
    print("\nTesting feeds (page 1 only)...\n")
    for source, lang, category, url in FEEDS:
        _, msg = load_feed(url)
        flag = "OK  " if msg.startswith("OK") else "FAIL"
        print(f"{flag} | {source:20s} | {category:10s} | {msg:40s} | {url}")
        time.sleep(1)


def collect(pages: int, max_per_feed: int, max_per_source: int,
            max_per_category: int, delay: float):
    OUT_DIR.mkdir(exist_ok=True)
    articles = load_existing()
    counts = Counter(a["source"] for a in articles.values())
    cat_counts = Counter(a["category"] for a in articles.values())
    print(f"Already collected: {len(articles)} articles")
    print(f"Per category so far: {dict(cat_counts)}\n")

    # Process the scarcest categories first; general feeds always last.
    feeds = sorted(FEEDS, key=lambda f: (f[2] == "general", cat_counts[f[2]]))

    for source, lang, feed_cat, feed_url in feeds:
        cap = SOURCE_CAPS.get(source, max_per_source)
        if counts[source] >= cap:
            print(f"[{source} | {feed_cat}] source cap reached ({cap}) - skipping")
            continue
        if feed_cat != "general" and cat_counts[feed_cat] >= max_per_category:
            print(f"[{source} | {feed_cat}] category cap reached "
                  f"({max_per_category}) - skipping")
            continue

        print(f"[{source} | {feed_cat}] {feed_url}")
        f_pages, f_max = FEED_LIMITS.get(source, (pages, max_per_feed))
        entries, msg = load_feed_paged(feed_url, f_pages, delay,
                                       wanted=f_max * 3)
        if not entries:
            print(f"   ! skipped: {msg}")
            continue
        print(f"   {msg}")

        taken = 0
        for entry in entries:
            if taken >= f_max:
                break
            if counts[source] >= cap:
                print(f"   source cap of {cap} reached for {source}")
                break
            if feed_cat != "general" and cat_counts[feed_cat] >= max_per_category:
                print(f"   category cap of {max_per_category} reached for {feed_cat}")
                break
            url = entry.get("link", "")
            if not url or url in articles:
                continue
            if not allowed_by_robots(url):
                continue
            try:
                content = fetch_text(url)
            except Exception as e:
                print(f"   ! failed {url}: {e}")
                time.sleep(delay)
                continue
            time.sleep(delay)

            if len(content.split()) < MIN_WORDS:
                continue

            tags = [t.get("term", "") for t in entry.get("tags", []) if t.get("term")]
            if feed_cat != "general":
                category = feed_cat
            else:
                category = map_category(tags, url, entry.get("title", "")) or "other"

            articles[url] = {
                "id": hashlib.md5(url.encode()).hexdigest()[:12],
                "title": entry.get("title", "").strip(),
                "content": content,
                "date": parse_date(entry),
                "category": category,
                "tags": tags,
                "source": source,
                "language": lang,
                "url": url,
            }
            counts[source] += 1
            cat_counts[category] += 1
            taken += 1
        print(f"   + {taken} new articles (total for {source}: {counts[source]})")
        save(articles)

    print(f"\nDone. Total articles: {len(articles)}")


def recategorize():
    """Re-map 'general'/'other' categories of existing articles using tags+URL."""
    articles = load_existing()
    changed = 0
    for a in articles.values():
        if a["category"] in ("general", "other"):
            new = map_category(a.get("tags", []), a["url"], a.get("title", "")) or "other"
            if new != a["category"]:
                a["category"] = new
                changed += 1
    save(articles)
    print(f"Recategorized {changed} articles.")


def summary():
    path = OUT_DIR / "articles.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    print("\n--- Dataset summary ---")
    print("\nBy source/language:")
    print(df.groupby(["source", "language"]).size())
    print("\nBy category:")
    print(df["category"].value_counts())
    print("\nSource x category:")
    print(pd.crosstab(df["source"], df["category"]))
    print("\nBy language:")
    print(df["language"].value_counts())
    print("\nDate range:", df["date"].min(), "->", df["date"].max())
    print("Avg words/article:", int(df["content"].str.split().str.len().mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", action="store_true",
                    help="list category feeds found on DISCOVER_SITES")
    ap.add_argument("--test", action="store_true", help="only test the feeds")
    ap.add_argument("--recategorize", action="store_true",
                    help="re-map categories of already collected articles")
    ap.add_argument("--pages", type=int, default=5,
                    help="max feed pages to read per feed (default 5)")
    ap.add_argument("--max-per-feed", type=int, default=40,
                    help="max new articles per feed (default 40)")
    ap.add_argument("--max-per-source", type=int, default=400,
                    help="max articles per source (default 400)")
    ap.add_argument("--max-per-category", type=int, default=200,
                    help="max articles per explicit category (default 200)")
    ap.add_argument("--delay", type=float, default=1.5,
                    help="seconds between requests (default 1.5)")
    args = ap.parse_args()

    if args.discover:
        discover(DISCOVER_SITES)
    elif args.test:
        test_feeds()
    elif args.recategorize:
        recategorize()
        summary()
    else:
        collect(args.pages, args.max_per_feed, args.max_per_source,
                args.max_per_category, args.delay)
        summary()
