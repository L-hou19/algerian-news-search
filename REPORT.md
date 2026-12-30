# Design and Implementation of an Information Retrieval System for Algerian News Articles

## Abstract

This project implements a bilingual information retrieval pipeline over a collected corpus of Algerian news. It covers article collection and cleaning, French and Arabic text preprocessing, inverted indexing, Boolean retrieval, TF-IDF with cosine similarity, BM25, and a small Flask search interface. A pooled evaluation compares retrieval quality and query-time costs across preprocessing configurations. Initial results show small gains from stemming in French and a larger gain from Arabic stemming, while French spaCy lemmatization performed below the stemmed alternatives in this run. The evaluation is exploratory because it uses ten queries per language and assistant-generated relevance judgments.

## Research question

**How do text preprocessing and ranking techniques affect relevance and efficiency for French and Arabic search over Algerian news articles?**

## Corpus

The current cleaned corpus contains **1,863 articles**: **1,268 French** and **595 Arabic**. Articles contain an identifier, title, body, publication date, category, tags, source, language, and URL. The recorded date range is 20 May 2024 to 12 November 2026, and the average article body is about 455 words.

The collection combines nine Algerian news sources. The largest groups are Algerie360 (400), Ennahar (292), Echorouk (288), TSA Algerie (290), Algerie Eco (259), and Algerie Focus (220). Smaller groups include Le Matin d'Algerie (50), DzFoot (49), and El Khabar (15). Category counts are politics 468, economy 380, sports 312, technology 202, society 198, culture 105, and other 198. The source and language distribution is uneven, especially for Arabic, so these results should not be generalized to the full Algerian news ecosystem.

## System

The collection script reads RSS feeds, extracts article text, stores metadata in JSONL and CSV, and limits requests using robots.txt checks and delays. A cleaning pass removes repeated boilerplate and near-duplicate items. Article titles are indexed together with the body text.

Preprocessing is applied consistently to documents and queries. The evaluated presets are:

- `raw`: tokenization only, retaining original case and forms.
- `norm`: lowercase and normalize accents in French or common letter variants in Arabic.
- `stop`: normalization plus language stop-word removal.
- `stem`: normalization plus Snowball French or ISRI Arabic stemming.
- `full`: normalization, stop-word removal, and stemming.
- `lemma`: French spaCy lemmatization; Arabic does not use this preset.

Each language and preset has an inverted index storing term frequencies, document lengths, and article metadata. Ranked retrieval uses TF-IDF with cosine similarity or BM25. Boolean search supports `AND`, `OR`, `NOT`, parentheses, and implicit `AND`; because Boolean matching does not produce a relevance score, its results are ordered newest first.

The Flask app provides a query box, language, method, preset, and result-count selectors. Results display the title, source, date, category, excerpt, and source link.

## Evaluation method

There are ten topic-based queries for each language, including entity queries and short, medium, and longer queries. The complete query list is in `queries.json`; per-query binary relevance rules are in `eval/relevance_rules.md`.

Pooling took the union of the top ten results for BM25, TF-IDF, and Boolean search across every available preset. The resulting pools contain **183 French** and **170 Arabic query-document pairs**. Each row is labeled relevant or non-relevant. In this run, those judgments were made by the assistant from the result title and a 500-character preview; they have not been independently reviewed by a human. The scores therefore provide a reproducible pilot analysis, not validated relevance measurements.

We report macro-averaged precision, recall, F1, and average precision at depth 10 (MAP@10) across the ten queries. Recall is measured relative to the judged pool: documents that no evaluated configuration retrieved are not included. This is a standard pooling approximation, but it may favor configurations that contributed documents to the pool. Query latency is averaged over three local retrieval runs per query. Vocabulary size is reported as the index term count. Latencies are small and machine-dependent; use them as rough comparisons rather than production performance claims.

## Results

### Best F1@10 observed for each method

| Language | Method | Preset | P@10 | R@10 | F1@10 | MAP@10 | ms/query | Terms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| French | BM25 | stem | 0.770 | 0.749 | 0.692 | 0.703 | 0.425 | 16,921 |
| French | TF-IDF + cosine | stem | 0.770 | 0.748 | 0.690 | 0.701 | 0.370 | 16,921 |
| French | Boolean | raw | 0.560 | 0.527 | 0.483 | 0.445 | 0.025 | 33,803 |
| Arabic | BM25 | full | 0.560 | 0.832 | 0.604 | 0.714 | 0.149 | 9,969 |
| Arabic | TF-IDF + cosine | stem | 0.560 | 0.826 | 0.602 | 0.707 | 0.150 | 10,153 |
| Arabic | Boolean | stem | 0.420 | 0.674 | 0.458 | 0.569 | 0.035 | 10,153 |

Complete aggregate and per-query tables are in `eval/results_fr.csv`, `eval/results_ar.csv`, `eval/per_query_fr.csv`, and `eval/per_query_ar.csv`.

### Effect of preprocessing

For French BM25, raw preprocessing reaches F1@10 0.689 and stemming/full preprocessing reaches 0.692. This is a small difference on ten queries. Lemmatization reaches 0.671, with MAP@10 0.682 and query latency 1.246 ms. In this evaluation it did not improve retrieval over stemming and was slower. The full preset is somewhat faster than stemming in this run, but the absolute timing differences are tiny.

For Arabic BM25, F1@10 rises from 0.559 with raw tokens to 0.582 with stop-word removal, 0.602 with stemming, and 0.604 with the full preset. TF-IDF follows a similar pattern: raw F1@10 is 0.544, stem is 0.602, and full is 0.591. Arabic stemming therefore gives the clearest measured quality improvement in this pilot. It does not reduce latency here: BM25 averages about 0.06 ms/query on raw and 0.15–0.17 ms/query on stem/full. The vocabulary is smaller, though: full uses 9,969 terms versus 30,920 raw, a reduction of about 68%.

For French, the full vocabulary has 16,814 terms versus 33,803 raw, about 50% fewer. BM25 latency averages 0.365 ms/query raw and 0.271 ms/query full; stemming averages 0.425 ms/query. This suggests vocabulary size alone does not determine query time, particularly at this corpus scale.

### Effect of ranking method

BM25 and TF-IDF are close on the best French stemmed results (F1@10 0.692 and 0.690). In Arabic, BM25 full and TF-IDF stem are also close (0.604 and 0.602). These small margins do not establish a reliable winner, especially with ten queries and assistant-labeled judgments.

Boolean F1@10 is lower: 0.483 for French and 0.458 for Arabic in the best observed presets. This reflects both exact-match constraints and its newest-first ordering. Precision at 10 divides by ten even if fewer than ten documents match, so Boolean precision can be lower when its result set is short. The comparison is informative about this implementation, but it does not compare a ranked Boolean result list with the ranked methods.

## Discussion and limitations

The system demonstrates the complete course pipeline from collection to search and evaluation. The current evidence suggests that Arabic stemming may help substantially more than French stemming, while spaCy lemmatization did not help the French queries selected here. Ranked retrieval outperforms the current Boolean baseline on F1@10, and BM25 and TF-IDF remain close.

Several limits matter when interpreting these results:

1. Relevance labels are assistant judgments based on titles and short previews. Human reviewers should confirm them, especially borderline cases, before citing the values as final.
2. Ten queries per language give a noisy estimate. Differences of a few thousandths of F1 may be due to query selection or judgments. Per-query results should be reviewed before claiming a consistent improvement.
3. Recall is approximate because it is calculated against the retrieval pool, not every document in the corpus.
4. The pool is built from the evaluated configurations, which can give those configurations a small advantage.
5. The corpus has language and source imbalances, and a 2024–2026 snapshot cannot represent every topic or publisher.
6. Latency comes from local, repeated query runs over a small collection. It is a rough relative measure, not a deployment benchmark.

The next evaluation improvement should be independent human review of the qrels and a larger, more varied query set. A paired statistical comparison would be useful only after that judgment set is stable.

## Reproduction

From `scraping/`, install dependencies from `requirements.txt`, download the NLTK stop-word lists and French spaCy model as described in `README.md`, then rebuild indexes and run the evaluation commands in `eval/run_notes.md`. Start the user interface with `python app.py` and open <http://127.0.0.1:5000>.
