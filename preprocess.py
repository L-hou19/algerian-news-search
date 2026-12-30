"""
Step 2 - Text Preprocessing for the Algerian News Search Engine
----------------------------------------------------------------
Language-aware pipeline (French + Arabic) where every step can be switched
on/off, so you can measure its effect on retrieval (your research question).

Pipeline per document:
    clean  ->  tokenize  ->  lowercase  ->  min-length/number filter
           ->  stop-word removal  ->  stemming OR lemmatization  ->  normalization

Install:
    pip install nltk
    (stop-words corpus is downloaded automatically on first use; if that
     fails, small built-in fallback lists are used and a warning is printed)
    Optional, French lemmatization:
        pip install spacy && python -m spacy download fr_core_news_sm

Use from other scripts (steps 3-5):
    from preprocessing import Config, PRESETS, preprocess, build_corpus
    tokens = preprocess("Le président reçoit l'ambassadeur", "fr", PRESETS["full"])
    corpus = build_corpus(PRESETS["full"], lang="fr")   # {doc_id: [tokens]}
    q_tokens = preprocess(query, "fr", PRESETS["full"]) # SAME config for queries!

Command line:
    python preprocessing.py --stats            # vocab size / avg tokens per preset
    python preprocessing.py --sample           # show tokens of one article per preset
    python preprocessing.py --sample --lang ar
"""

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path("data/articles.jsonl")


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    normalize: bool = True         # fr: strip accents | ar: unify alef/ya/ta-marbuta
    remove_stopwords: bool = True
    stem: bool = True              # Snowball (fr) / ISRI (ar)
    lemmatize: bool = False        # spaCy, French only (ignored for Arabic)
    lowercase: bool = True
    min_len: int = 2               # drops elisions like l', d', j'
    keep_numbers: bool = True


# Presets = the experiments for your report (ablation study)
PRESETS = {
    "raw":   Config(normalize=False, remove_stopwords=False, stem=False,
                    lowercase=False, min_len=1),
    "norm":  Config(remove_stopwords=False, stem=False),            # lowercase + normalize
    "stop":  Config(stem=False),                                    # + stop-words
    "stem":  Config(remove_stopwords=False),                        # lowercase + normalize + stem
    "full":  Config(),                                              # everything
    "lemma": Config(stem=False, lemmatize=True),                    # fr only, needs spaCy
}


# ----------------------------------------------------------------------
# Text cleaning / normalization
# ----------------------------------------------------------------------
_AR_MARKS = re.compile("[\u0640\u064B-\u065F\u0670]")   # tatweel + diacritics (tashkeel)
_AR_MAP = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # أ إ آ ٱ -> ا
    "\u0649": "\u064A",                                                               # ى -> ي
    "\u0629": "\u0647",                                                               # ة -> ه
})
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02BC": "'", "\u00B4": "'", "`": "'"})
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

# Website boilerplate lines ("Lire aussi : <other article title>", "Suivez-nous"...).
# Extend this list after inspecting your own data (see README notes).
_BOILERPLATE_LINE = re.compile(
    r"^[^\w\n]*(?:[àa]\s+lire\s+(?:aussi|également)|lire\s+(?:aussi|également|la\s+suite|plus)"
    r"|suivez[\s-]+nous|partager\s+(?:sur|cet)|abonnez[\s-]+vous"
    r"|اقرأ\s+أيضا|اقرأ\s+ايضا|إقرأ\s+أيضا|اقرأ\s+المزيد|قراءة\s+المزيد|تابعونا).*$",
    re.IGNORECASE | re.MULTILINE,
)
# "10 000" / "1 250 000" (space or narrow no-break space) -> "10000"
_THOUSANDS = re.compile(r"\b\d{1,3}(?:[\u00A0\u202F ]\d{3})+\b")


def clean(text: str, lang: str) -> str:
    """Unicode clean-up that is always applied (needed for correct tokenization)."""
    text = unicodedata.normalize("NFC", text).translate(_QUOTES)
    text = text.replace("aujourd'hui", "aujourdhui").replace("Aujourd'hui", "aujourdhui")
    if lang == "ar":
        # Diacritics are non-alphanumeric and would split words in the tokenizer.
        text = _AR_MARKS.sub("", text)
    text = _BOILERPLATE_LINE.sub("", text)
    text = _THOUSANDS.sub(lambda m: re.sub(r"[\u00A0\u202F ]", "", m.group()), text)
    return text


def normalize_token(tok: str, lang: str) -> str:
    """Accent stripping (fr) / Arabic letter unification (ar)."""
    if lang == "ar":
        return tok.translate(_AR_MAP)
    tok = tok.replace("\u0153", "oe").replace("\u00E6", "ae")      # œ, æ
    tok = unicodedata.normalize("NFKD", tok)
    return "".join(c for c in tok if not unicodedata.combining(c))


def tokenize(text: str) -> list:
    return _TOKEN.findall(text)


# ----------------------------------------------------------------------
# Stop-words (NLTK, with small built-in fallback)
# ----------------------------------------------------------------------
_FALLBACK_STOPWORDS = {
    "fr": """a au aux avec ce ces dans de des du elle en et eux il ils je la le les
        leur lui ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu
        que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l
        m n s t y ete etait etant suis es est sommes etes sont sera seront serait
        avons avez ont eu avait avaient aura auront etre avoir fait faire plus tout
        tous cette cet entre apres avant sous comme aussi tres donc si ni car dont
        ou ainsi alors depuis selon vers chez sans contre""".split(),
    "ar": """في من على إلى الى عن مع هذا هذه ذلك تلك التي الذي الذين هو هي هم هن أن إن
        كان كانت يكون ما لا لم لن قد كل بعد قبل بين عند حتى أو و ثم أي إذا كما لكن
        غير بعض هناك هنا نحن أنا أنت وقد فقد منذ خلال عبر حول دون ضد لدى أمام أيضا
        وفي ومن وعلى وإلى وهو وهي كانوا ان""".split(),
}
_NLTK_NAMES = {"fr": "french", "ar": "arabic"}

# NLTK's French list is short (no "cette", "plus", "aussi"...), so we add more.
# Write words in their normal spelling; they are normalized like the tokens.
_EXTRA_STOPWORDS = {
    "fr": """cet cette ces cela ceci celui celle ceux celles plus aussi tout tous toute
        toutes entre ainsi comme selon après avant sans vers chez contre depuis pendant
        lors alors donc encore déjà quand comment quel quelle quels quelles quelque
        quelques plusieurs autre autres même mêmes très tel telle tels telles peut
        peuvent doit doivent ici ça deux trois quatre cinq an ans année années lire
        pourtant cependant toutefois afin ailleurs lorsque puisque quoique""".split(),
    "ar": """خلال قبل بعد عبر حسب حول لدى ضمن عند منذ حتى نحو إزاء أمام امام هؤلاء اللذين
        اللواتي سوى فقط أيضا ايضا لكن إذ اذ إذا اذا لقد قال قالت كانت كانوا تكون يكون
        حيث بينما اليوم أمس غدا تم يتم""".split(),
}
# Latin-script function words that appear inside Arabic articles
_LATIN_STOP = """the of and to in a is are was for on with at by from as it that this
    these those de la le les du des et en un une au aux pour sur dans par que qui est
    sont pas ne se ce cet cette ces""".split()


def _raw_stopwords(lang: str) -> set:
    try:
        from nltk.corpus import stopwords
        try:
            return set(stopwords.words(_NLTK_NAMES[lang]))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words(_NLTK_NAMES[lang]))
    except Exception as e:  # nltk missing or download failed
        print(f"[warn] NLTK stop-words unavailable for '{lang}' ({type(e).__name__}); "
              f"using small built-in fallback list", file=sys.stderr)
        return set(_FALLBACK_STOPWORDS[lang])


@lru_cache(maxsize=None)
def get_stopwords(lang: str, normalize: bool) -> frozenset:
    """Stop-word set in the SAME form as the tokens it will be compared with."""
    words = {w.lower() for w in _raw_stopwords(lang)}
    words |= {w.lower() for w in _EXTRA_STOPWORDS.get(lang, [])}
    if lang == "ar":
        words |= set(_LATIN_STOP)
    if normalize:
        words = {normalize_token(w, lang) for w in words}
    return frozenset(words)


# ----------------------------------------------------------------------
# Stemmers / lemmatizer
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_stemmer(lang: str):
    if lang == "fr":
        from nltk.stem.snowball import FrenchStemmer
        return FrenchStemmer()
    from nltk.stem.isri import ISRIStemmer
    return ISRIStemmer()


@lru_cache(maxsize=None)
def get_spacy():
    try:
        import spacy
        return spacy.load("fr_core_news_sm", disable=["parser", "ner"])
    except Exception as e:
        raise RuntimeError(
            "French lemmatization needs spaCy: pip install spacy && "
            "python -m spacy download fr_core_news_sm"
        ) from e


# ----------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------
def preprocess(text: str, lang: str, cfg: Config = PRESETS["full"]) -> list:
    """Turn raw text into a list of index terms. Use the SAME cfg for documents
    and queries, otherwise terms will not match."""
    text = clean(text or "", lang)

    # 1) tokenization (+ lemmatization for French if requested)
    if cfg.lemmatize and lang == "fr":
        tokens = [t.lemma_ for t in get_spacy()(text) if t.is_alpha or t.like_num]
    else:
        tokens = tokenize(text)

    # 2) lowercasing
    if cfg.lowercase:
        tokens = [t.lower() for t in tokens]

    stop = get_stopwords(lang, cfg.normalize) if cfg.remove_stopwords else frozenset()
    stemmer = get_stemmer(lang) if (cfg.stem and not cfg.lemmatize) else None

    out = []
    for tok in tokens:
        if len(tok) < cfg.min_len:
            continue
        if not cfg.keep_numbers and tok.isdigit():
            continue
        norm = normalize_token(tok, lang) if cfg.normalize else tok
        if norm in stop or tok in stop:
            continue
        if lang == "ar" and len(norm) > 3 and norm[0] == "\u0648" and norm[1:] in stop:
            continue  # conjunction "و" glued to a stop-word: وفي، وعلى، وقد
        if stemmer is not None:
            # stem the ORIGINAL (accented) form: Snowball/ISRI expect it,
            # then normalize the resulting stem
            stem = stemmer.stem(tok)
            norm = normalize_token(stem, lang) if cfg.normalize else stem
        if len(norm) >= max(cfg.min_len, 1):
            out.append(norm)
    return out


# ----------------------------------------------------------------------
# Corpus helpers (used by the next steps)
# ----------------------------------------------------------------------
def load_articles(path: Path = DATA_PATH, lang: str = None) -> list:
    arts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            if lang is None or a.get("language") == lang:
                arts.append(a)
    return arts


def doc_text(article: dict) -> str:
    """Text that gets indexed: title + content."""
    return f"{article.get('title', '')}. {article.get('content', '')}"


def build_corpus(cfg: Config, lang: str, path: Path = DATA_PATH) -> dict:
    """{doc_id: [terms]} for all articles of one language."""
    return {a["id"]: preprocess(doc_text(a), lang, cfg) for a in load_articles(path, lang)}


# ----------------------------------------------------------------------
# Command-line tools
# ----------------------------------------------------------------------
def show_stats(path: Path):
    arts = load_articles(path)
    for lang in ("fr", "ar"):
        docs = [a for a in arts if a.get("language") == lang]
        if not docs:
            continue
        print(f"\n=== {lang.upper()}: {len(docs)} documents ===")
        print(f"{'preset':8s} {'avg tokens/doc':>15s} {'vocab size':>11s} {'vs raw':>8s}")
        base = None
        for name, cfg in PRESETS.items():
            if cfg.lemmatize and lang != "fr":
                continue  # lemmatization is French-only
            try:
                toks = [preprocess(doc_text(a), lang, cfg) for a in docs]
            except RuntimeError as e:
                print(f"{name:8s} skipped: {e}")
                continue
            vocab = {t for d in toks for t in d}
            avg = sum(len(d) for d in toks) / len(toks)
            base = base or len(vocab)
            print(f"{name:8s} {avg:15.1f} {len(vocab):11d} {len(vocab) / base:8.0%}")


def show_sample(path: Path, lang: str, n_tokens: int = 25):
    docs = load_articles(path, lang)
    if not docs:
        print("no documents for", lang)
        return
    a = docs[0]
    text = doc_text(a)
    print(f"Title: {a['title']}\nSource: {a['source']}\n")
    for name, cfg in PRESETS.items():
        if cfg.lemmatize and lang != "fr":
            continue  # lemmatization is French-only
        try:
            toks = preprocess(text, lang, cfg)
        except RuntimeError as e:
            print(f"[{name}] skipped: {e}\n")
            continue
        print(f"[{name}] {len(toks)} tokens")
        print("   ", " ".join(toks[:n_tokens]), "...\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true", help="vocab size per preset")
    ap.add_argument("--sample", action="store_true", help="show tokens of one article")
    ap.add_argument("--lang", default="fr", choices=["fr", "ar"])
    ap.add_argument("--data", default=str(DATA_PATH))
    args = ap.parse_args()
    if args.stats:
        show_stats(Path(args.data))
    elif args.sample:
        show_sample(Path(args.data), args.lang)
    else:
        ap.print_help()
