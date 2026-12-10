# User Guide

## Start the app
Install the requirements and run `streamlit run app.py`. The local page opens in your browser. The included records are illustrative examples, not real or live news.

## Use the dashboard
The first view shows the number of loaded articles, number of categories, category counts, and automated sentiment distribution. Review these as exploratory indicators.

## Analyze an article
Expand **Analyze one article** and choose a sample headline. The app shows an extractive summary, detected language, and rule-based entity hints. Check the original text before using any output.

## Explore themes
Expand **Explore topics**, select LDA or NMF, choose a topic count, then fit. Topic words are labels for patterns in the loaded corpus; they are not verified themes.

## Ask a question
The demo handles questions about totals, sentiment, topics, languages, summaries, and headline search. Example: “How many positive articles are there?” Unsupported questions return a general overview.

## Bring your own data
Use CSV columns `title,text,category,language,published_at,source`. Save the file as `data/raw/sample_news.csv` or adapt `config/settings.py`. Keep a copy of your original source data.

## Troubleshooting
- `ModuleNotFoundError`: activate the virtual environment and reinstall `requirements.txt`.
- No topics appear: use several non-empty documents with varied vocabulary.
- Language shows `unknown`: install requirements; very short text may remain ambiguous.
- Translation unavailable: no provider is configured; use original text or implement a reviewed provider.
- Port conflict: run `streamlit run app.py --server.port 8502`.
