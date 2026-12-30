# Evaluation run record

- Environment: project `.venv`, Python 3.14, NLTK 3.10.4, spaCy 3.8.18, and `fr_core_news_sm` 3.8.0. NLTK French and Arabic stop-word lists loaded (157 and 754 words).
- Indexes rebuilt from the current corpus for `raw`, `norm`, `stop`, `stem`, and `full` in both languages, plus French `lemma`.
- Pool: top 10 per query, method, and selected preset; Boolean included for queries with Boolean expressions. French: 183 query-document rows; Arabic: 170.
- Judgments: every pool row is labeled `0` or `1`. Labels are assistant relevance judgments based on titles and 500-character previews, following the per-query rules in `relevance_rules.md`. A human has not independently validated these labels; treat the metrics as provisional until reviewed.
- Corpus: 1,268 French and 595 Arabic articles in `data/articles.jsonl`.
- Metrics: macro averages over 10 queries per language. Recall is relative to the judged retrieval pool. MAP is computed over the retrieved depth (10). Latency is local query time and should be treated as approximate.

## Commands

Run from `scraping/`:

```bash
.venv/bin/python -m pip install nltk spacy
.venv/bin/python -m nltk.downloader -q stopwords
.venv/bin/python -m spacy download fr_core_news_sm
.venv/bin/python indexer.py --build --langs fr ar --presets raw norm stop stem full
.venv/bin/python indexer.py --build --langs fr --presets lemma
.venv/bin/python evaluate.py pool --pool-presets raw norm stop stem full lemma
# Review judgments before making research claims.
.venv/bin/python evaluate.py score --presets raw norm stop stem full lemma
```

Arabic has no `lemma` preset; the spaCy model used here is French-only.

## Selected results

| Language | Method / preset | P@10 | R@10 | F1@10 | MAP | ms/query | Terms |
|---|---|---:|---:|---:|---:|---:|---:|
| French | BM25 / stem | 0.770 | 0.749 | 0.692 | 0.703 | 0.43 | 16,921 |
| French | TF-IDF / stem | 0.770 | 0.748 | 0.690 | 0.701 | 0.37 | 16,921 |
| French | Boolean / stem | 0.560 | 0.527 | 0.483 | 0.430 | 0.05 | 16,921 |
| French | BM25 / lemma | 0.760 | 0.713 | 0.671 | 0.682 | 1.25 | 21,270 |
| French | TF-IDF / lemma | 0.750 | 0.699 | 0.659 | 0.654 | 1.21 | 21,270 |
| French | Boolean / lemma | 0.550 | 0.522 | 0.475 | 0.433 | 2.42 | 21,270 |
| Arabic | BM25 / full | 0.560 | 0.832 | 0.604 | 0.714 | 0.15 | 9,969 |
| Arabic | TF-IDF / stem | 0.560 | 0.826 | 0.602 | 0.707 | 0.15 | 10,153 |
| Arabic | Boolean / stem | 0.420 | 0.674 | 0.457 | 0.569 | 0.03 | 10,153 |

The differences are small and based on 10 queries per language. Boolean lists are ordered newest first, while ranked lists use relevance scores; interpret those comparisons with that difference and the relevance-label caveat in mind. In this run, French stemming and Arabic stemming improve on the corresponding raw BM25 scores; French spaCy lemmatization scores lower and has higher query latency than the stemmed presets.
