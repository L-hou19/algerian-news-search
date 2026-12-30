# Algerian News Search

Search in Arabic or French and compare how **BM25**, **TF-IDF** and **Boolean queries** rank the same documents. The Flask interface lets you switch preprocessing methods while keeping the query fixed.

[Project report](report.pdf) · [Methods and results](REPORT.md) · [Evaluation tables](eval/) · [Test queries](queries.json)

## Try six fictional articles

Run these commands in a fresh checkout with Python 3.10 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Flask
mkdir -p data
cp -n examples/articles.jsonl data/articles.jsonl
python indexer.py --build --langs fr ar --presets raw norm
python app.py
```

Open [localhost:5000](http://127.0.0.1:5000). Try `Sétif AND tramway` in French with Boolean search, then try `الطاقة الشمسية` in Arabic with BM25. Switch between raw and normalized tokens to compare `Setif` with `Sétif`. The sample links are placeholders.

## Working with a larger collection

Use the schema in [examples/articles.jsonl](examples/articles.jsonl) for records you have permission to use. Replace the sample in `data/articles.jsonl` and rebuild the indexes before restarting Flask. Only load indexes you build locally.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
python -m spacy download fr_core_news_sm
python indexer.py --build --langs fr ar --presets raw norm stop stem full
python indexer.py --build --langs fr --presets lemma
```

The original experiment covered 1,863 articles and ten queries per language. Arabic BM25 F1@10 rose from 0.559 with raw tokens to 0.604 with full preprocessing. The relevance judgments were AI-assisted and have no independent human validation. The tables refer to the original collection. The published files omit article bodies, previews and serialized indexes.

**Team** · Hamzaoui Hanafi Abderraouf, Choutri Maamoune and Bendahmouche Abderraouf
